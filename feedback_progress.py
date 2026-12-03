"""Paradigm-independent correct-time progress feedback, schema 1.

All timestamps use the same host monotonic clock. Published predictions are held
until the next publication. Rendering reads snapshots; it never changes decoding.
"""
import multiprocessing as mp
import numpy as np


class PredictionEvents:
    """Bounded shared ring; append/read must use the existing prediction lock.

    Only published events go here. The reader sequence is separate from prediction
    IDs (which can have gaps caused by skipped decoder windows).
    """
    def __init__(self, capacity=4096):
        self.capacity = capacity
        self.data = mp.RawArray('d', capacity * 5)
        self.written = mp.RawValue('q', 0)

    def append(self, timestamp, label, test_id, stimulus_id, prediction_id):
        i = self.written.value
        np.frombuffer(self.data).reshape(self.capacity, 5)[i % self.capacity] = (
            timestamp, label, test_id, stimulus_id, prediction_id)
        self.written.value = i + 1

    def read_since(self, cursor):
        stop = self.written.value
        if cursor == stop:
            return [], stop, 0
        lost = max(0, stop - cursor - self.capacity)
        start = max(cursor, stop - self.capacity)
        data = np.frombuffer(self.data).reshape(self.capacity, 5)
        rows = data[np.arange(start, stop) % self.capacity].copy().tolist()
        return rows, stop, lost


class FeedbackProgress:
    def __init__(self):
        self.pending = []
        self.presented_key = None
        self.active = None
        self.segments = []
        self.last_time = None
        self.held = (0, 0, 0)  # test, stimulus, label
        self.last_prediction_id = 0
        self.invalid_reason = None

    def presentation(self, timestamp, spec):
        """Call AFTER swap return; spec=None means no scored cued segment."""
        key = (spec['test_id'], spec['segment']) if spec else None
        if key == self.presented_key:
            return
        self.pending.append((float(timestamp), 0, dict(spec) if spec else None))
        self.presented_key = key

    def _advance(self, timestamp):
        if self.last_time is not None and timestamp < self.last_time:
            self.invalid_reason = 'out_of_order_event'
            return
        s = self.active
        if s is not None and self.last_time is not None:
            begin = max(self.last_time, s['start'])
            stop = min(timestamp, s['budget_end'])
            if stop > begin and self.held == (s['test_id'], s['stimulus_id'], s['target']):
                s['correct_seconds'] += stop - begin
        self.last_time = timestamp

    def consume(self, predictions, watermark, lost=0):
        """watermark is read inside the publication lock, after event snapshot."""
        if lost:
            self.invalid_reason = 'prediction_event_overflow'
        events = self.pending + [(float(p[0]), 1, p) for p in predictions]
        self.pending = []
        for timestamp, kind, payload in sorted(events, key=lambda e: (e[0], e[1])):
            if timestamp > watermark:
                self.pending.append((timestamp, kind, payload))
                continue
            self._advance(timestamp)
            if kind == 1:
                _, label, test_id, stimulus_id, prediction_id = payload
                self.held = (int(test_id), int(stimulus_id), int(label))
                self.last_prediction_id = int(prediction_id)
            else:
                if self.active is not None:
                    self.active['actual_end'] = timestamp
                    self.active['completed_budget'] = timestamp >= self.active['budget_end']
                    self.active['valid'] = self.invalid_reason is None
                self.active = None
                if payload is not None:
                    budget = max(0., min(payload['planned_seconds'],
                        payload.get('test_deadline', float('inf')) - timestamp))
                    s = dict(payload, start=timestamp, budget_seconds=budget,
                             budget_end=timestamp+budget, correct_seconds=0., actual_end=None,
                             completed_budget=False, valid=self.invalid_reason is None)
                    self.segments.append(s)
                    self.active = s
        self._advance(float(watermark))

    def view(self, test_id, segment):
        s = self.active
        matching = s is not None and (s['test_id'], s['segment']) == (test_id, segment)
        valid = bool(matching and s['budget_seconds'] > 0 and self.invalid_reason is None)
        return dict(ratio=min(1., max(0., s['correct_seconds']/s['budget_seconds'])) if valid else 0.,
                    valid=valid, asof=self.last_time,
                    correct_seconds=s['correct_seconds'] if matching else 0.,
                    budget_seconds=s['budget_seconds'] if matching else 0.,
                    last_prediction_id=self.last_prediction_id)


def draw_cue_progress(stim, graphics, label, ratio):
    """Fixed red outline, dark interior, matching red fill; no text or animation."""
    x, y = stim.positions[label-1]
    half = stim.square_side / 2
    height, gap = stim.square_side * .08, stim.square_side * .12
    left, right = x-half, x+half
    bottom, top = y-half-gap-height, y-half-gap
    border = max(1., min(3., height*.2))
    graphics.glColor3f(1., 0., 0.)
    # _draw_quad takes x0, y0, x1, y1.
    stim._draw_quad(left, bottom, right, top)
    graphics.glColor3f(.08, .08, .08)
    stim._draw_quad(left+border, bottom+border, right-border, top-border)
    if ratio > 0:
        width = (right-left-2*border)*min(1., max(0., ratio))
        graphics.glColor3f(1., 0., 0.)
        stim._draw_quad(left+border, bottom+border, left+border+width, top-border)
