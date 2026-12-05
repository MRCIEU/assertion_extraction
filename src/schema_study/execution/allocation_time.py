"""Stop only at complete scientific-operation boundaries before allocation expiry."""
import time
from collections import defaultdict, deque

class PlannedStop(Exception):
    """No incomplete scientific operation is committed as a completed result."""

class AllocationTime:
    def __init__(self, seconds, publication_seconds=900, clock=time.monotonic):
        if seconds<=0 or not 0<publication_seconds<seconds:raise ValueError('Invalid allocation time reserve')
        self.clock=clock;self.deadline=clock()+seconds;self.publication_seconds=publication_seconds
        self.recent=defaultdict(lambda:deque(maxlen=16));self.stop_requested=False
    def request_stop(self,*_):self.stop_requested=True
    def can_start(self,kind,initial_seconds):
        estimate=max([initial_seconds]+list(self.recent[kind]))*1.5
        return not self.stop_requested and self.deadline-self.clock()>self.publication_seconds+estimate
    def observe(self,kind,seconds):
        if seconds<0:raise ValueError('Negative operation time')
        self.recent[kind].append(seconds)
    def observation(self):
        return {'remaining_seconds':max(0,self.deadline-self.clock()),'publication_reserve_seconds':self.publication_seconds,'signal_received':self.stop_requested,'recent_operation_seconds':{k:list(v) for k,v in self.recent.items()}}
