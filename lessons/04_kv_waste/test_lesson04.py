"""Lesson 4 tests: the contiguous pool allocator does what we think it does."""
from contiguous_pool import ContiguousPool


def test_allocate_and_free_merges_holes():
    pool = ContiguousPool(100)
    a, b, c = pool.allocate(30), pool.allocate(30), pool.allocate(30)
    assert (a, b, c) == (0, 30, 60)
    assert pool.total_free() == 10

    pool.free(a, 30)
    pool.free(c, 30)
    assert pool.holes == [(0, 30), (60, 40)]        # c's block merged with the 10 free slots at the end

    pool.free(b, 30)
    assert pool.holes == [(0, 100)]                 # everything merged back into one hole


def test_external_fragmentation_blocks_allocation():
    pool = ContiguousPool(100)
    a, b, c = pool.allocate(40), pool.allocate(20), pool.allocate(40)
    pool.free(a, 40)
    pool.free(c, 40)
    assert pool.total_free() == 80                  # 80 slots free in total...
    assert pool.largest_hole() == 40                # ...but split in two pieces of 40
    assert pool.allocate(50) is None                # so a request for 50 cannot start
