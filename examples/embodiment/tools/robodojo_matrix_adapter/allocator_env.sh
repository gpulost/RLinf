#!/usr/bin/env bash
# Source before starting Python/Ray. Unset option leaves environment untouched.
configure_sft80000_allocator() {
  if [[ ! -v SFT80000_MALLOC_ARENA_MAX ]]; then
    return 0
  fi
  if [[ ! "$SFT80000_MALLOC_ARENA_MAX" =~ ^[1-9][0-9]*$ ]]; then
    echo 'SFT80000_MALLOC_ARENA_MAX must be a positive integer' >&2
    return 2
  fi
  if [[ -v MALLOC_ARENA_MAX && "$MALLOC_ARENA_MAX" != "$SFT80000_MALLOC_ARENA_MAX" ]]; then
    echo 'Existing MALLOC_ARENA_MAX conflicts with SFT80000_MALLOC_ARENA_MAX' >&2
    return 2
  fi
  export MALLOC_ARENA_MAX="$SFT80000_MALLOC_ARENA_MAX"
  export ROBODOJO_EXPECT_MALLOC_ARENA_MAX="$SFT80000_MALLOC_ARENA_MAX"
}
