#!/usr/bin/env bash
# READ-ONLY. Changes nothing. Run it, then paste the whole output back to me.
# Usage: bash 01_check_server.sh 2>&1 | tee ~/arbiter_check.txt   (or /srv/arbiter_root/arbiter_check.txt)
sec() { printf '\n===== %s =====\n' "$1"; }

sec "identity"; hostname; whoami; date -u; uname -srm; grep PRETTY_NAME /etc/os-release
sec "tmux (long jobs must run inside it)"; command -v tmux || echo "tmux NOT FOUND"
sec "GPUs: model, memory used/total, utilisation"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv
sec "processes currently on the GPUs (other people's work)"
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory,name --format=csv
sec "driver / CUDA ceiling"; nvidia-smi | sed -n '1,4p'
sec "disk"; df -h /data 2>/dev/null | cat; echo; ls -la /srv/arbiter_root 2>/dev/null | head -40
sec "does /srv/arbiter_root/arbiter already exist?"
[ -e /srv/arbiter_root/arbiter ] && echo "EXISTS: $(ls /srv/arbiter_root/arbiter)" || echo "no, good"
sec "memory / cpu"; free -g; nproc
sec "limits"; ulimit -a | egrep "open files|max user processes|virtual memory"
sec "shared memory (PyTorch/vLLM need a few GB)"; df -h /dev/shm | cat
sec "compilers (no sudo, so these must already exist if JIT kernels are needed)"
for c in gcc g++ nvcc ninja make; do printf '%-6s' "$c"; command -v $c || echo "not found"; done
sec "python / conda already present (we will NOT use them)"
command -v python3 && python3 --version; command -v conda || echo "no conda on PATH"
sec "ports already listening on 8000-8100 (pick a free one for vLLM)"
ss -ltn 2>/dev/null | awk 'NR==1 || $4 ~ /:80[0-9][0-9]$|:8100$/' | cat
sec "outbound connectivity (HTTP status; 000 = blocked)"
for u in https://pypi.org/simple/ https://files.pythonhosted.org https://github.com https://huggingface.co https://repo.anaconda.com https://conda.anaconda.org https://download.pytorch.org https://www.ebi.ac.uk https://cf.10xgenomics.com https://zenodo.org; do
  printf '%-40s' "$u"; curl -s -o /dev/null -w '%{http_code}\n' --max-time 12 -I "$u" || echo 000
done
echo; echo "===== done ====="
