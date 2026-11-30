#![cfg(feature = "vec-pool")]

use unyk::collections::VecPool;

#[test]
fn growth_preserves_live_handles_and_removal_reuses_slots() {
    let mut pool = VecPool::new();
    let handles: Vec<_> = (0..65).map(|value| pool.acquire(value)).collect();
    assert_eq!(pool.len(), 65);
    assert!(!pool.is_occupied(0));
    assert_eq!(pool.take(usize::MAX), None);
    assert_eq!(pool.take(handles[7]), Some(7));
    assert!(pool.release(handles[32]));
    assert!(!pool.release(handles[32]));
    assert_eq!(pool.acquire(100), handles[32]);
    assert_eq!(pool.acquire(200), handles[7]);
    assert_eq!(pool[handles[64]], 64);
    for (_, value) in pool.iter_mut().rev() {
        *value += 1;
    }
    assert_eq!(pool[handles[32]], 101);
    assert_eq!(pool[handles[7]], 201);
}

#[test]
fn drops_live_values_after_a_destructor_panics() {
    use std::{cell::Cell, panic::catch_unwind};

    struct Value<'a> {
        drops: &'a Cell<usize>,
        panics: bool,
    }

    impl Drop for Value<'_> {
        fn drop(&mut self) {
            self.drops.set(self.drops.get() + 1);
            assert!(!self.panics, "injected destructor panic");
        }
    }

    let drops = Cell::new(0);
    let mut pool = VecPool::new();
    let removed = pool.acquire(Value {
        drops: &drops,
        panics: false,
    });
    pool.acquire(Value {
        drops: &drops,
        panics: true,
    });
    pool.acquire(Value {
        drops: &drops,
        panics: false,
    });
    assert!(pool.release(removed));
    assert!(catch_unwind(std::panic::AssertUnwindSafe(|| drop(pool))).is_err());
    assert_eq!(drops.get(), 3);
}
