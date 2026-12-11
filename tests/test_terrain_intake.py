"""Unit tests for terrain reconnaissance windowing, jack-slot masking, and slicing."""

from __future__ import annotations

import unittest

from outrigger_span_r.terrain_intake import (
    JackPadReading,
    OutriggerCandidate,
    SurveyWindow,
    TerrainIntakeService,
    candidate_from_dict,
    slice_micro_batches,
)


def _make_candidate(
    pad_config_id: str,
    survey_ts_ms: int,
    slots: tuple[JackPadReading, ...],
    incident_id: str = "INC-100",
    truck_unit: str = "LADDER-01",
) -> OutriggerCandidate:
    return OutriggerCandidate(
        incident_id=incident_id,
        truck_unit=truck_unit,
        brigade_id="brigade-alpha",
        pad_config_id=pad_config_id,
        survey_ts_ms=survey_ts_ms,
        rule_version="fire-span-v2",
        jack_slots=slots,
        slope_deg=1.8,
        wind_moment_knm=42.0,
        nominal_span_m=5.2,
    )


class TestTerrainIntake(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = TerrainIntakeService()
        self.base_slots = (
            JackPadReading("FL", True, 240.0, 2.4, 0.40),
            JackPadReading("FR", True, 260.0, 2.4, 0.40),
            JackPadReading("RL", True, 250.0, 2.2, 0.40),
            JackPadReading("RR", True, 250.0, 2.2, 0.40),
        )

    def test_half_open_survey_window_boundary_clipping(self) -> None:
        window = SurveyWindow(start_ms=1000, end_ms=2000)
        candidates = [
            _make_candidate("CFG-BEFORE", 999, self.base_slots),
            _make_candidate("CFG-START", 1000, self.base_slots),
            _make_candidate("CFG-INNER", 1500, self.base_slots),
            _make_candidate("CFG-END", 2000, self.base_slots),
            _make_candidate("CFG-AFTER", 2001, self.base_slots),
        ]
        batch = self.svc.ingest(candidates, window=window)
        self.assertEqual([s.pad_config_id for s in batch.samples], ["CFG-INNER", "CFG-START"])
        self.assertEqual(batch.dropped_before_window, 1)
        self.assertEqual(batch.dropped_at_or_after_window, 2)

    def test_padded_and_inactive_jack_slots_do_not_alter_metrics(self) -> None:
        clean = _make_candidate("CFG-PAD", 1200, self.base_slots)
        padded_slots = self.base_slots + (
            JackPadReading("PAD-1", False, -999.0, 0.0, 0.0, is_padding=True),
            JackPadReading("PAD-2", True, 9999.0, 9.9, 1.5, is_padding=True),
            JackPadReading("CURB-BLOCK", False, 10.0, 0.1, 0.1, is_padding=False),
        )
        padded = _make_candidate("CFG-PAD", 1200, padded_slots)

        m_clean = self.svc.mask_candidate(clean)
        m_padded = self.svc.mask_candidate(padded)
        self.assertIsNotNone(m_clean)
        self.assertIsNotNone(m_padded)
        assert m_clean is not None and m_padded is not None
        self.assertEqual(m_clean.effective_bearing_kpa, m_padded.effective_bearing_kpa)
        self.assertEqual(m_clean.min_active_bearing_kpa, m_padded.min_active_bearing_kpa)
        self.assertEqual(m_clean.effective_span_ratio, m_padded.effective_span_ratio)
        self.assertEqual(m_clean.pad_utilization, m_padded.pad_utilization)
        self.assertEqual(m_padded.active_jack_count, 4)
        self.assertEqual(m_padded.padded_slot_count, 3)

    def test_all_inactive_slots_are_dropped(self) -> None:
        empty_slots = (
            JackPadReading("P1", False, 0.0, 0.0, 0.0, is_padding=True),
            JackPadReading("P2", False, None, 0.0, 0.0, is_padding=False),
        )
        batch = self.svc.ingest([_make_candidate("CFG-NONE", 1100, empty_slots)])
        self.assertEqual(batch.accepted_count, 0)
        self.assertEqual(batch.dropped_no_active_jacks, 1)

    def test_canonical_ordering_independent_of_arrival_order(self) -> None:
        c1 = _make_candidate("CFG-C", 1300, self.base_slots, incident_id="INC-02")
        c2 = _make_candidate("CFG-A", 1400, self.base_slots, incident_id="INC-01")
        c3 = _make_candidate("CFG-B", 1200, self.base_slots, incident_id="INC-01")
        batch_fwd = self.svc.ingest([c1, c2, c3])
        batch_rev = self.svc.ingest([c3, c1, c2])
        self.assertEqual(
            [s.canonical_key for s in batch_fwd.samples],
            [s.canonical_key for s in batch_rev.samples],
        )
        self.assertEqual(
            [s.pad_config_id for s in batch_fwd.samples],
            ["CFG-A", "CFG-B", "CFG-C"],
        )

    def test_slice_micro_batches_deterministic_partition(self) -> None:
        cands = [_make_candidate(f"CFG-{i:02d}", 1000 + i, self.base_slots) for i in range(7)]
        batch = self.svc.ingest(list(reversed(cands)))
        chunks = slice_micro_batches(batch.samples, batch_size=3)
        self.assertEqual([len(chunk) for chunk in chunks], [3, 3, 1])
        flattened = [item.pad_config_id for chunk in chunks for item in chunk]
        self.assertEqual(flattened, [f"CFG-{i:02d}" for i in range(7)])

    def test_candidate_from_dict_handles_null_padding_slots(self) -> None:
        payload = {
            "incident_id": "INC-77",
            "truck_unit": "LADDER-03",
            "pad_config_id": "CFG-DICT",
            "survey_ts_ms": 1500,
            "jack_slots": [
                {"slot_id": "FL", "active": True, "bearing_kpa": 210.0, "extension_m": 2.3},
                None,
            ],
            "slope_deg": 1.2,
            "wind_moment_knm": 30.0,
        }
        cand = candidate_from_dict(payload)
        masked = self.svc.mask_candidate(cand)
        self.assertIsNotNone(masked)
        assert masked is not None
        self.assertEqual(masked.active_jack_count, 1)
        self.assertEqual(masked.padded_slot_count, 1)

    def test_invalid_survey_window_and_batch_size_raise(self) -> None:
        with self.assertRaises(ValueError):
            SurveyWindow(start_ms=2000, end_ms=2000)
        with self.assertRaises(ValueError):
            slice_micro_batches((), batch_size=0)


if __name__ == "__main__":
    unittest.main()
