"""A shared pool of KV cache memory where every request needs ONE contiguous block.

Think of the pool as one long strip of slots (one slot = one token's keys and values):

    [ req A: 1,300 slots |  free 400  | req B: 800 slots |  free 900  | req C ... ]

To start a request we must find a single free gap ("hole") big enough for its whole
reservation. When a request finishes, its slots become a hole again, and neighbouring
holes are merged.

The problem: holes appear in random places with random sizes. You can have 1,300 free
slots in total, split as 400 + 900, and still be unable to start a request that needs 1,000.
That is EXTERNAL fragmentation.
"""


class ContiguousPool:
    def __init__(self, num_slots):
        self.num_slots = num_slots
        self.holes = [(0, num_slots)]          # free gaps as (start, length), sorted by start

    def allocate(self, n):
        """First fit: use the first hole that is big enough. Returns the start slot, or None."""
        for i, (start, length) in enumerate(self.holes):
            if length >= n:
                if length == n:
                    self.holes.pop(i)
                else:
                    self.holes[i] = (start + n, length - n)
                return start
        return None

    def free(self, start, n):
        """Give the slots back and merge with neighbouring holes."""
        self.holes.append((start, n))
        self.holes.sort()
        merged = [self.holes[0]]
        for s, length in self.holes[1:]:
            last_s, last_len = merged[-1]
            if last_s + last_len == s:         # touching the previous hole: merge
                merged[-1] = (last_s, last_len + length)
            else:
                merged.append((s, length))
        self.holes = merged

    def total_free(self):
        return sum(length for _, length in self.holes)

    def largest_hole(self):
        return max((length for _, length in self.holes), default=0)
