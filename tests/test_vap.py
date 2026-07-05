import numpy as np

from src.vap import turn_shift_edge, _VapModel, VapDetector


def test_edge_fires_once_per_yield_and_rearms():
    latched = False
    emits = []
    for p in [0.1, 0.3, 0.65, 0.7, 0.4, 0.2, 0.8]:  # up-cross, hold, drop below hysteresis, up-cross
        emit, latched = turn_shift_edge(p, 0.6, latched)
        emits.append(emit)
    assert emits == [False, False, True, False, False, False, True]


def test_hysteresis_holds_latch_on_small_dip():
    # dips to 0.55 (within threshold-hysteresis=0.5) must NOT re-arm -> no second emit
    _, latched = turn_shift_edge(0.7, 0.6, False)  # -> True, latched
    emit, latched = turn_shift_edge(0.55, 0.6, latched)
    assert (emit, latched) == (False, True)


def test_predict_reads_p_future_listener_channel():
    m = _VapModel.__new__(_VapModel)

    class Fake:
        def process_vap(self, x1, x2):
            self.seen = (len(x1), len(x2))
        def get_result(self):
            return {"p_future": [0.2, 0.9]}  # [P(user holds), P(robot holds)]

    m.m = Fake()
    p_shift, p_barge = m.predict(np.zeros(1120, np.float32), np.zeros(1120, np.float32))
    assert p_shift == 0.9 and p_barge == 0.2  # shift = robot(listener) future prob
    assert m.m.seen == (1120, 1120)


def test_disabled_model_runs_noop():
    import asyncio
    d = VapDetector.__new__(VapDetector)
    d._model = type("M", (), {"ok": False})()
    asyncio.run(d.run())  # returns immediately, no crash
