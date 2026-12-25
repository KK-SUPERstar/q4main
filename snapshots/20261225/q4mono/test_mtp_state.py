import sys
sys.path.insert(0, '/home/user/q4mono')
from mtp_state import *

m = MtpStateManager(['gdn0', 'gdn1', 'gdn2', 'gdn39'], max_k=2)
assert m.committed_position() == 0
# normal accept 2 of 3 (K=2) -> deferred success
tx = m.begin_verify(7, 0, [101, 102, 103])
assert m.phase is MtpPhase.VERIFYING
assert all(s == (0, 0) for s in m.snapshot().values())
m.stage_commit(2, [101, 102])
assert m.committed_position() == 0               # deferred: not visible yet
assert all(v[0] == 0 and v[1] == 0 for v in m.snapshot().values())
done = m.finalize_commit()
assert done.accepted == 2 and m.committed_position() == 2
assert all(v == (2, 2) for v in m.snapshot().values())  # slots[1] for accepted=2
m.end_step()
# accept 1 of 2
m.begin_verify(7, 2, [201, 202])
m.stage_commit(1, [201]); m.finalize_commit(); m.end_step()
assert all(v == (3, 1) for v in m.snapshot().values())
# reject all / abort during verifying leaves committed untouched
m.begin_verify(7, 3, [301, 302, 303])
m.rollback('target_mismatch')
assert m.committed_position() == 3 and all(v == (3, 1) for v in m.snapshot().values())
m.end_step()
# rollback after staging also leaves state untouched
m.begin_verify(7, 3, [401, 402])
m.stage_commit(2, [401, 402]); m.rollback('copy_fence_failed')
assert m.committed_position() == 3 and all(v == (3, 1) for v in m.snapshot().values())
m.end_step()
# invalid paths
for fn in (lambda: m.stage_commit(1, [1]),                     # idle
           lambda: m.begin_verify(7, 3, [1] * 4)):             # > K+1
    try: fn(); raise AssertionError
    except MtpProtocolError: pass
m.begin_verify(7, 3, [501, 502])
try: m.stage_commit(3, [501, 502]); raise AssertionError
except MtpProtocolError: pass
try: m.stage_commit(1, [999]); raise AssertionError
except MtpProtocolError: pass
m.rollback(); m.end_step()
# mismatched layer position rejected at begin
m.layers['gdn0'].committed_pos = 9
try: m.begin_verify(7, 3, [601]); raise AssertionError
except MtpProtocolError: pass
print('mtp_state tests passed')
