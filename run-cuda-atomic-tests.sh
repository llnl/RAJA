#!/usr/bin/env bash
# Run from a Slurm GPU allocation. Build directories are in this shared repo.
# /usr/bin/srun selects Slurm instead of the Flux wrapper on PATH.

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
status=0
test_names=(
  test-atomic-incdec
  test-atomic-ref-constructor
  test-atomic-ref-accessors
  test-atomic-ref-exchanges
  test-atomic-ref-addsub
  test-atomic-ref-minmax
  test-atomic-ref-bitwise
)
for cuda_version in 12.2.2 12.6.0 12.9.1 13.1.1; do
  build_dir="${repo_dir}/build_cuda_atomic/${cuda_version}"
  missing=0
  for test_name in "${test_names[@]}"; do
    if [[ ! -x "${build_dir}/test/${test_name}.exe" ]]; then
      printf 'Missing CUDA %s test: %s\n' "$cuda_version" "$test_name" >&2
      missing=1
    fi
  done
  if (( missing )); then status=1; continue; fi

  printf '\nCUDA %s atomic tests\n' "$cuda_version"
  /usr/bin/srun --overlap -n 1 --gpus 1 \
    ctest --test-dir "$build_dir" --output-on-failure \
      -R '^test-atomic.*[.]exe$' || status=1
done

exit "$status"
