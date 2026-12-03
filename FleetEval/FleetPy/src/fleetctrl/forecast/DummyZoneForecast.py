"""FleetPy adapter for a replaceable forecasting model.

One model prediction per decision time is cached. All query methods use the same
snapshot and assume constant predicted OD rates after that time; this dummy does
not have a learned multi-step horizon. Arrivals mean destination trip counts,
not completion-time estimates or available vehicles. Sampling uses a local RNG.

Optional JSON cold-start artifact:
  {"zone_id_type": "fleetpy", "zone_ids": [0, 1],
   "prior_od_counts": [[0, 2], [1, 0]]}
All active zones must occur exactly once. "tlc" IDs are translated using the
taxi_zone column in general_information.csv. Counts are per configured forecast
resolution. Relative model paths resolve against FleetPy's main directory.
"""
import csv
import json
from pathlib import Path

import numpy as np

from src.fleetctrl.forecast.ForecastZoneSystemBase import ForecastZoneSystemBase
from src.fleetctrl.forecast.dummy_model import DummyPersistenceModel, ForecastFeatures


INPUT_PARAMETERS_DummyZoneForecast = {
    "doc": "Replaceable dummy model adapter: observed OD persistence, zero/prior cold start, cached forecasts.",
    "inherit": "ForecastZoneSystemBase",
    "input_parameters_mandatory": ["op_temporal_resolution"],
    "input_parameters_optional": ["op_forecast_lookback", "op_forecast_scale",
                                  "op_forecast_model_path", "op_forecast_seed"],
    "mandatory_modules": [], "optional_modules": [],
}


class DummyZoneForecast(ForecastZoneSystemBase):
    def __init__(self, zone_network_dir, scenario_parameters, dir_names, operator_attributes):
        super().__init__(zone_network_dir, scenario_parameters, dir_names, operator_attributes)
        self.zone_ids = tuple(sorted(z for z in self.get_all_zones() if z >= 0))
        self.zone_index = {z: i for i, z in enumerate(self.zone_ids)}
        self.fc_temp_resolution = float(operator_attributes["op_temporal_resolution"])
        self.lookback = float(operator_attributes.get("op_forecast_lookback", self.fc_temp_resolution))
        self.output_scale = float(operator_attributes.get("op_forecast_scale", 1.0))
        if (not np.isfinite([self.fc_temp_resolution, self.lookback, self.output_scale]).all()
                or min(self.fc_temp_resolution, self.lookback) <= 0 or self.output_scale < 0):
            raise ValueError("Positive finite resolution/lookback and nonnegative finite forecast scale required")
        self.rng = np.random.default_rng(int(operator_attributes.get("op_forecast_seed", 0)))
        self.history = []
        self.now = None
        self._prediction = None
        self.inference_count = 0
        # This is the only model loading point; no loading on each inference.
        self.model = self._load_model(operator_attributes.get("op_forecast_model_path"), dir_names)
        self.log_path = (Path(dir_names["output"]) / "dummy_forecast.csv"
                         if dir_names.get("output") else None)

    def _load_model(self, filename, dir_names):
        prior = None
        if filename:
            path = Path(filename)
            if not path.is_absolute():
                path = Path(dir_names["main"]) / path
            artifact = json.loads(path.read_text())
            ids = artifact["zone_ids"]
            kind = artifact.get("zone_id_type", "fleetpy")
            if kind == "tlc":
                if self.general_info_df is None or "taxi_zone" not in self.general_info_df:
                    raise ValueError("TLC IDs require general_information.csv with taxi_zone")
                crosswalk = {int(row.taxi_zone): int(z) for z, row in self.general_info_df.iterrows()}
                ids = [crosswalk[z] for z in ids]
            elif kind != "fleetpy":
                raise ValueError("zone_id_type must be fleetpy or tlc")
            if len(set(ids)) != len(ids) or set(ids) != set(self.zone_ids):
                raise ValueError("Model zone IDs must cover all active zones exactly once")
            prior = np.asarray(artifact["prior_od_counts"], dtype=float)
            self._validate_matrix(prior)
            order = [ids.index(z) for z in self.zone_ids]
            prior = prior[np.ix_(order, order)]
        return DummyPersistenceModel(prior)

    def _validate_matrix(self, matrix):
        if (matrix.shape != (len(self.zone_ids), len(self.zone_ids))
                or not np.isfinite(matrix).all() or (matrix < 0).any()):
            raise ValueError("Model must return finite nonnegative N x N OD counts")

    def register_new_request(self, sim_time, plan_request):
        origin = self.get_zone_from_pos(plan_request.get_o_stop_info()[0])
        destination = self.get_zone_from_pos(plan_request.get_d_stop_info()[0])
        if not np.isfinite(sim_time) or origin not in self.zone_index or destination not in self.zone_index:
            raise ValueError("Observed request must have finite time and mapped origin/destination")
        self.history.append((sim_time, origin, destination))

    def register_rejected_request(self, sim_time, plan_request):
        # Rejected demand was already observed in register_new_request. Do not
        # count it a second time or train only on requests which got served.
        pass

    def time_trigger(self, sim_time):
        if not np.isfinite(sim_time) or (self.now is not None and sim_time < self.now):
            raise ValueError("Forecast decision times must be finite and nondecreasing")
        if sim_time != self.now:
            self.history = [r for r in self.history if r[0] >= sim_time - self.lookback]
            self.now = sim_time
            self._prediction = None

    def _predict(self):
        if self._prediction is None:
            observed = np.zeros((len(self.zone_ids), len(self.zone_ids)))
            for time, origin, destination in self.history:
                if self.now - self.lookback <= time <= self.now:
                    observed[self.zone_index[origin], self.zone_index[destination]] += 1
            observed.setflags(write=False)
            features = ForecastFeatures(self.zone_ids, self.now, self.lookback,
                                        self.fc_temp_resolution, observed)
            prediction = np.asarray(self.model.predict(features), dtype=float)
            self._validate_matrix(prediction)
            prediction = prediction * self.output_scale
            self._validate_matrix(prediction)
            self._prediction = prediction.copy()
            self.inference_count += 1
            if self.log_path:
                exists = self.log_path.exists()
                with self.log_path.open("a", newline="") as stream:
                    writer = csv.writer(stream)
                    if not exists:
                        writer.writerow(["as_of", "zone_id", "departures", "destinations", "resolution_seconds",
                                         "observations", "used_cold_start", "output_scale"])
                    for i, zone in enumerate(self.zone_ids):
                        writer.writerow([self.now, zone, prediction[i].sum(), prediction[:, i].sum(),
                                         self.fc_temp_resolution, observed.sum(), observed.sum() == 0, self.output_scale])
        return self._prediction

    def _counts(self, t0, t1, aggregation_level=None, scale=None):
        if aggregation_level is not None:
            raise NotImplementedError("Only configured zone-level forecasts are supported")
        if self.now is None:
            raise RuntimeError("Call time_trigger(as_of) before querying forecasts")
        multiplier = 1.0 if scale is None else float(scale)
        if (not np.isfinite([t0, t1, multiplier]).all() or t0 < self.now
                or t1 < t0 or multiplier < 0):
            raise ValueError("Expected a future interval t1 >= t0 >= as_of and nonnegative finite scale")
        return self._predict() * ((t1 - t0) / self.fc_temp_resolution) * multiplier

    def get_trip_departure_forecasts(self, t0, t1, aggregation_level=None, scale=None):
        counts = self._counts(t0, t1, aggregation_level, scale).sum(axis=1)
        return dict(zip(self.zone_ids, map(float, counts)))

    def get_trip_arrival_forecasts(self, t0, t1, aggregation_level=None, scale=None):
        counts = self._counts(t0, t1, aggregation_level, scale).sum(axis=0)
        return dict(zip(self.zone_ids, map(float, counts)))

    def get_trip_od_forecasts(self, t0, t1, aggregation_level=None, scale=None):
        counts = self._counts(t0, t1, aggregation_level, scale)
        return {o: {d: float(counts[i, j]) for j, d in enumerate(self.zone_ids)}
                for i, o in enumerate(self.zone_ids)}

    def draw_future_request_sample(self, t0, t1, request_attribute=None, attribute_value=None, scale=None):
        if request_attribute is not None or attribute_value is not None:
            raise NotImplementedError("Dummy forecaster does not model request attributes")
        counts = self._counts(t0, t1, scale=scale)
        samples = []
        for i, origin in enumerate(self.zone_ids):
            for j, destination in enumerate(self.zone_ids):
                number = self.rng.poisson(counts[i, j])
                origins = self.get_all_nodes_in_zone(origin)
                destinations = self.get_all_nodes_in_zone(destination)
                for _ in range(number):
                    samples.append((float(self.rng.uniform(t0, t1)),
                                    (int(self.rng.choice(origins)), None, None),
                                    (int(self.rng.choice(destinations)), None, None)))
        return sorted(samples, key=lambda sample: sample[0])
