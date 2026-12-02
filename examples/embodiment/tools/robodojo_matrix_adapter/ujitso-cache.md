# Optional shared UJITSO cache

`SFT80000_UJITSO_CACHE_DIR` opts into an existing, writable, absolute cache
directory with no whitespace. The driver adds Kit settings for local PhysX
mesh caching and this datastore to the RoboDojo task configuration. Each
World and candidate must use a runtime with `physx_cache_audit.py`; it records
its effective settings in a private output directory and fails on a mismatch.
The feature is absent by default and does not alter task assets or collider
parameters.

The cache can also contain renderer data. Pin the image/Kit/PhysX version and
compare physics, pixels and closed-loop behavior before deploying; check the
actual cache directory, capacity, concurrent writer behavior and hit evidence.
Never treat a configured path alone as proof of a performance improvement.
