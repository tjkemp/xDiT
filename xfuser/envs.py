import os
import torch
import diffusers
from collections.abc import MutableMapping
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional
from packaging import version

try:
    import torch_musa
except ModuleNotFoundError:
    pass

from xfuser.compat import declared_floor, version_at_least
from xfuser.logger import init_logger

logger = init_logger(__name__)

if TYPE_CHECKING:
    MASTER_ADDR: str = ""
    MASTER_PORT: Optional[int] = None
    CUDA_HOME: Optional[str] = None
    LOCAL_RANK: int = 0
    CUDA_VISIBLE_DEVICES: Optional[str] = None
    XDIT_LOGGING_LEVEL: str = "INFO"
    CUDA_VERSION: version.Version
    TORCH_VERSION: version.Version


environment_variables: Dict[str, Callable[[], Any]] = {
    # ================== Runtime Env Vars ==================
    # used in distributed environment to determine the master address
    "MASTER_ADDR": lambda: os.getenv("MASTER_ADDR", ""),
    # used in distributed environment to manually set the communication port
    "MASTER_PORT": lambda: int(os.getenv("MASTER_PORT", "0")) if "MASTER_PORT" in os.environ else None,
    # path to cudatoolkit home directory, under which should be bin, include,
    # and lib directories.
    "CUDA_HOME": lambda: os.environ.get("CUDA_HOME", None),
    # local rank of the process in the distributed setting, used to determine
    # the GPU device id
    "LOCAL_RANK": lambda: int(os.environ.get("LOCAL_RANK", "0")),
    # used to control the visible devices in the distributed setting
    "CUDA_VISIBLE_DEVICES": lambda: os.environ.get("CUDA_VISIBLE_DEVICES", None),
    # this is used for configuring the default logging level
    "XDIT_LOGGING_LEVEL": lambda: os.getenv("XDIT_LOGGING_LEVEL", "INFO"),
    # this is used to set the static scale for AITER FP8 attention when descale vectors are used
    "AITER_FP8_STATIC_SCALE_WITH_DESCALE": lambda: os.environ.get("XFUSER_AITER_FP8_STATIC_SCALE_WITH_DESCALE", None),
    "AITER_SAGE_V2_BLOCK_R": lambda: os.environ.get("XFUSER_AITER_SAGE_V2_BLOCK_R", "128"),
    "XDIT_FBCACHE_THRESH": lambda: os.environ.get("XDIT_FBCACHE_THRESH", None),
    # opt-in breakdown of where a memory-efficient fill spends its time. Off by default because an
    # honest breakdown has to synchronise at each phase boundary, and that serialises a fill which
    # otherwise overlaps its reads, broadcasts and sharding: measured 2.3x slower with it on.
    "XDIT_FILL_PHASE_TIMING": lambda: os.environ.get("XDIT_FILL_PHASE_TIMING", "0"),
    # How many checkpoint shards a memory-efficient fill may hold in page cache, which is the read
    # speed against host cache trade. Streaming a shard in before mmap-reading it makes the read
    # bandwidth-bound rather than fault-bound (measured 0.62 -> 3.21 GB/s on local NVMe).
    #   0 - never stream; the read faults its way through mmap.
    #   1 - stream the shard about to be read, then consume it.
    #   2 - also stream the next shard while consuming this one, hiding that stream under the
    #       quantise and broadcast work, at the cost of a second shard resident.
    # These are reclaimable file-backed pages that the fill drops as it finishes each shard.
    "XDIT_WARM_SHARDS": lambda: os.environ.get("XDIT_WARM_SHARDS", "2"),
    # How Wan's cross-attention runs under tensor parallelism.
    #   sharded    - like self-attention: rows gathered into column-parallel Q, row-parallel output
    #                reduce-scattered (3 all-gathers + 3 reduce-scatters per block).
    #   replicated - full weights on every rank, applied to the local rows without communication
    #                (2 + 2 per block), at the memory of one unsharded cross-attention per block.
    "XDIT_WAN_TP_CROSS_ATTENTION": lambda: os.environ.get("XDIT_WAN_TP_CROSS_ATTENTION", "sharded"),
    # How tensor parallelism's all-gathers and reduce-scatters meet their GEMMs.
    #   none    - each collective, then its GEMM (or the reverse), on one stream.
    #   chunked - pipelined in XDIT_TP_OVERLAP_CHUNKS chunks, RCCL on a side stream
    #             (benchmarks/tp_comm_gemm_overlap.py measures the gain per site).
    #   symm_mem - torch's symm_mem fused AG+GEMM / GEMM+RS ops (NVLink; they
    #             segfault on torch 2.13 / ROCm 7.16). On ROCm, a torch patched with
    #             patches/pytorch runs them on SDMA engines with TORCH_SYMM_MEM_ENABLE_ROCM_SDMA=1.
    #   sdma    - ROCm: each all-gather + GEMM with the gather on SDMA copy engines, all peers at
    #             once, in XDIT_TP_OVERLAP_CHUNKS pieces whose GEMMs start as they land
    #             (layers/sdma_all_gather.py); reduce-scatters as with chunked.
    "XDIT_TP_COMM_OVERLAP": lambda: os.environ.get("XDIT_TP_COMM_OVERLAP", "none"),
    "XDIT_TP_OVERLAP_CHUNKS": lambda: os.environ.get("XDIT_TP_OVERLAP_CHUNKS", "4"),
    # For sdma: what releases the copies (gpu: a kernel after the symmetric-memory barrier; host:
    # the host, after waiting for it), and which way they move (push: each rank writes its pieces
    # into its peers; pull: each rank reads its peers' pieces).
    "XDIT_TP_SDMA_TRIGGER": lambda: os.environ.get("XDIT_TP_SDMA_TRIGGER", "gpu"),
    "XDIT_TP_SDMA_DIRECTION": lambda: os.environ.get("XDIT_TP_SDMA_DIRECTION", "push"),
    # For sdma: seconds a GPU-side wait for a piece (or a symmetric-memory barrier) may take before
    # it gives up; the op then raises on the next call instead of hanging.
    "XDIT_TP_SDMA_WAIT_S": lambda: os.environ.get("XDIT_TP_SDMA_WAIT_S", "30"),
    # For sdma: on, the reduce-scatters too push their partial sums on SDMA engines and reduce
    # them chunk by chunk; off, they run as with chunked.
    "XDIT_TP_SDMA_REDUCE_SCATTER": lambda: os.environ.get("XDIT_TP_SDMA_REDUCE_SCATTER", "off"),
    # ROCm: the TP SDMA paths (sdma, and symm_mem on torch's patched ROCm SDMA ops) share their
    # inboxes over hipIpc (core/distributed/ipc_workspace.py) instead of torch's symmetric-memory
    # workspace, whose rendezvous moves the buffers to system memory on amdgpu 6.16.x.
    # auto: on amdgpu < 7 or an unknown amdgpu version; 1: on any ROCm driver; 0: torch's workspace.
    "XDIT_TP_IPC_WORKSPACE": lambda: os.environ.get("XDIT_TP_IPC_WORKSPACE", "auto"),
    # 1: with XDIT_TP_COMM_OVERLAP=symm_mem, every TP site runs row-wise FP8 (activations quantized per
    # call, weights per output channel at sharding): torch's fused scaled AG+GEMM / GEMM+RS ops.
    "XDIT_TP_FP8": lambda: os.environ.get("XDIT_TP_FP8", "0"),
    # Pad the sequence so each TP rank holds a multiple of this many rows (1: no extra padding).
    "XDIT_TP_ROW_ALIGN": lambda: os.environ.get("XDIT_TP_ROW_ALIGN", "1"),
    # 1: the FP8 TP sites run persistent FlyDSL GEMMs on the SDMA transport (layers/tp_persistent.py): one launch
    # per all-gather + GEMM / GEMM + reduce-scatter, waiting on piece flags in-kernel. Needs XDIT_TP_FP8=1.
    "XDIT_TP_PERSISTENT": lambda: os.environ.get("XDIT_TP_PERSISTENT", "0"),
    # 1: with two TP groups on the node (e.g. U2 x TP4), the FP8 TP sites relay part of every transfer through
    # the other group's GPUs (layers/tp_relay.py); XDIT_TP_RELAY_DIRECT is the share that goes direct.
    "XDIT_TP_RELAY": lambda: os.environ.get("XDIT_TP_RELAY", "0"),
    "XDIT_TP_RELAY_DIRECT": lambda: os.environ.get("XDIT_TP_RELAY_DIRECT", "0.6"),
    # The reduce-scatter's direct share; pieces per relayed op (whole 256-row tiles, the last piece takes the
    # remainder; capped by the transport's sends per call). Wan TP4 x U2 720p on 8x MI355X: 2 pieces and 0.7 beat
    # 1 / 0.6 (11.29 -> 11.21 s/iter); 4 pieces lose (11.64: per-piece sends and waits on a bandwidth-bound RS).
    "XDIT_TP_RELAY_RS_DIRECT": lambda: os.environ.get("XDIT_TP_RELAY_RS_DIRECT", "0.7"),
    "XDIT_TP_RELAY_CHUNKS": lambda: os.environ.get("XDIT_TP_RELAY_CHUNKS", "2"),
    # 1: Wan TP blocks pipeline each attention's output projection (GEMM + reduce-scatter) through the residual
    # update and next norm into the next projection (all-gather + GEMM), piece by piece (tp_fp8_rs_norm_ag).
    # Needs XDIT_TP_FP8=1 and sharded cross-attention; pipelines with XDIT_TP_RELAY=1. Wan TP4 x U2 720p compiled,
    # 8x MI355X: 10.85 -> 10.70 s/iter (2 pieces); output within FP8 rounding of the unchained blocks.
    "XDIT_TP_RELAY_CHAIN": lambda: os.environ.get("XDIT_TP_RELAY_CHAIN", "0"),
    # 1: the relayed GEMM + reduce-scatter sends the peers' partial sums as FP8 e4m3 (one scale per row and 256
    # columns, quantized beside the GEMM; this rank's own part stays bf16, the sum is fp32): half the RS bytes.
    # Wan TP4 x U2 720p, 8x MI355X: 11.23 -> 10.85 s/iter; 1-step output as close to the bf16-TP reference as with
    # bf16 partials (PSNR 29.46 vs 29.40 dB). On by default; 0 sends bf16 partial sums.
    "XDIT_TP_RELAY_RS_FP8": lambda: os.environ.get("XDIT_TP_RELAY_RS_FP8", "1"),
    # With FP8 partials: eighths of the CUs the persistent GEMM leaves to the quantization running beside it.
    "XDIT_TP_RELAY_RS_FREE_CU_EIGHTHS": lambda: os.environ.get("XDIT_TP_RELAY_RS_FREE_CU_EIGHTHS", "3"),
    # For sdma: what a flag wait that gave up does. abort: the stream stays held and a watchdog
    # thread logs what was missing and aborts the process (no wrong output is used); raise: the
    # stream moves on (that call's output is wrong) and the next SDMA call raises.
    "XDIT_TP_SDMA_ON_TIMEOUT": lambda: os.environ.get("XDIT_TP_SDMA_ON_TIMEOUT", "abort"),
    # For sdma: run on a GPU architecture it has not been validated on (see sdma_all_gather.py).
    "XDIT_TP_SDMA_ALLOW_UNTESTED": lambda: os.environ.get("XDIT_TP_SDMA_ALLOW_UNTESTED", "0"),
    # For sdma: a prebuilt TP all-gather library (python xfuser/model_executor/layers/sdma_build.py
    # --out DIR); unset, it is built with hipcc on first use and cached. (XDIT_SDMA_LIB below is the
    # Ulysses transport's library.)
    "XDIT_TP_SDMA_LIB": lambda: os.environ.get("XDIT_TP_SDMA_LIB", ""),
    # SDMA transport (xfuser/core/distributed/sdma): a prebuilt library to load instead of building
    # transport.hip on first use; how long a flag wait may take before the process aborts with a log
    # of what was missing; and whether to run on GPU architectures the transport is not validated on.
    "XDIT_SDMA_LIB": lambda: os.environ.get("XDIT_SDMA_LIB", ""),
    "XDIT_SDMA_WAIT_S": lambda: os.environ.get("XDIT_SDMA_WAIT_S", "30"),
    "XDIT_SDMA_ALLOW_UNTESTED": lambda: os.environ.get("XDIT_SDMA_ALLOW_UNTESTED", "0"),
    # 1: a 2-rank Ulysses group (U2 under TP or CFG) sends through every GPU of the node, not only its
    # one link (core/distributed/sdma/relay.py). Needs every rank in 2-rank groups making the same calls.
    "XDIT_ULYSSES_SDMA_RELAY": lambda: os.environ.get("XDIT_ULYSSES_SDMA_RELAY", "0"),
}


def _is_hip():
    # A ROCm or CUDA build of torch can run with no visible GPU.
    return torch.version.hip is not None and torch.cuda.is_available()


def _is_cuda():
    return torch.version.cuda is not None and torch.cuda.is_available()


def _is_musa():
    try:
        if hasattr(torch, "musa") and torch.musa.is_available():
            return True
    except ModuleNotFoundError:
        return False


def _is_mps():
    return torch.backends.mps.is_available()


def _is_npu():
    try:
        if hasattr(torch, "npu") and torch.npu.is_available():
            return True
    except ModuleNotFoundError:
        return False


def get_device(local_rank: int) -> torch.device:
    if _is_cuda() or _is_hip():
        return torch.device("cuda", local_rank)
    elif _is_musa():
        return torch.device("musa", local_rank)
    elif _is_mps():
        return torch.device("mps")
    elif _is_npu():
        return torch.device("npu", local_rank)
    else:
        return torch.device("cpu")


def get_device_name() -> str:
    if _is_cuda() or _is_hip():
        return "cuda"
    elif _is_musa():
        return "musa"
    elif _is_mps():
        return "mps"
    elif _is_npu():
        return "npu"
    else:
        return "cpu"


def get_device_version():
    if _is_hip():
        hip_version = torch.version.hip
        hip_version = hip_version.split("-")[0]
        return hip_version
    elif _is_cuda():
        return torch.version.cuda
    elif _is_musa():
        return torch.version.musa
    elif _is_mps():
        return None
    elif _is_npu():
        return None
    else:
        return None


def get_torch_distributed_backend() -> str:
    if _is_cuda() or _is_hip():
        return "nccl"
    elif _is_musa():
        return "mccl"
    elif _is_mps():
        return "gloo"
    elif _is_npu():
        return "hccl"
    else:
        raise NotImplementedError("No Accelerators(AMD/NV/MTT GPU, AMD MI instinct accelerators) available")


def get_platform() -> str:
    if _is_cuda():
        return "cuda"
    elif _is_hip():
        return "rocm"
    elif _is_musa():
        return "musa"
    elif _is_mps():
        return "mps"
    elif _is_npu():
        return "npu"
    else:
        return "cpu"


variables: Dict[str, Callable[[], Any]] = {
    # ================== Other Vars ==================
    # used in version checking
    "CUDA_VERSION": lambda: version.parse(get_device_version() or "0.0"),
    "TORCH_VERSION": lambda: version.parse(version.parse(torch.__version__).base_version),
}


def _setup_musa(environment_variables, variables):
    musa = getattr(torch, "musa", None)
    if musa is None:
        return
    try:
        if musa.is_available():
            environment_variables["MUSA_HOME"] = lambda: os.environ.get("MUSA_HOME", None)
            environment_variables["MUSA_VISIBLE_DEVICES"] = lambda: os.environ.get("MUSA_VISIBLE_DEVICES", None)
            musa_ver = getattr(getattr(torch, "version", None), "musa", None)
            if musa_ver:
                variables["MUSA_VERSION"] = lambda: version.parse(musa_ver)
    except Exception:
        pass


try:
    _setup_musa(environment_variables, variables)
except (AttributeError, ModuleNotFoundError):
    pass


class _LazyPackagesInfo(MutableMapping):
    """Map each package key to the result of its check.

    A check runs when a caller first reads its key, and the mapping keeps the
    result. Thus importing a module that holds this mapping does not run the
    checks. Some checks query the device, which initializes the GPU runtime,
    and they must run after the process selects its device.
    """

    def __init__(self, checks: Dict[str, Callable[[], Any]]):
        self._checks = dict(checks)
        self._results: Dict[str, Any] = {}

    def __getitem__(self, key):
        if key not in self._results:
            # An unknown key raises KeyError, as in a dict.
            self._results[key] = self._checks[key]()
        return self._results[key]

    def __setitem__(self, key, value):
        self._results[key] = value

    def __delitem__(self, key):
        if key not in self:
            raise KeyError(key)
        self._checks.pop(key, None)
        self._results.pop(key, None)

    def __contains__(self, key):
        # Do not run the check: a membership test only asks for the key.
        return key in self._checks or key in self._results

    def __iter__(self):
        return iter(dict.fromkeys([*self._checks, *self._results]))

    def __len__(self):
        return len(self._checks.keys() | self._results.keys())

    def __repr__(self):
        pending = [key for key in self._checks if key not in self._results]
        return f"{type(self).__name__}({self._results!r}, pending={pending!r})"


class PackagesEnvChecker:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(PackagesEnvChecker, cls).__new__(cls)
            cls._instance.initialize()
        return cls._instance

    def initialize(self):
        # Do not run the checks here. Modules import this checker, and some
        # checks query the device (see _LazyPackagesInfo).
        self.packages_info = _LazyPackagesInfo(
            {
                "has_aiter": self.check_aiter,
                "has_flash_attn": self.check_flash_attn,
                "has_flash_attn_3": self._check_flash_attn_3,
                "has_flash_attn_4": self._check_flash_attn_4,
                "has_long_ctx_attn": self.check_long_ctx_attn,
                "has_npu_flash_attn": self.check_npu_flash_attn,
            }
        )

    def check_aiter(self):
        """Return True if the device has an AITER architecture and AITER loads."""
        if not torch.cuda.is_available():
            return False
        if not self._on_mi3xx() and not self._on_rdna4() and not self._on_gfx1250():
            return False
        # Import here: xfuser.core imports this module when it loads.
        from xfuser.core.utils.aiter_imports import import_failure_reason, load_aiter

        if load_aiter() is not None:
            return True
        if _is_hip():
            logger.warning(
                "Using AMD GPUs, but AITER is not available (%s), defaulting to other attention mechanisms",
                import_failure_reason("aiter"),
            )
        return False

    def check_flash_attn(self):
        if not torch.cuda.is_available():
            return False

        # Check if torch_npu is available
        if _is_npu():
            logger.info("flash_attn is not ready on torch_npu for now")
            return False

        if _is_musa():
            logger.info("Flash Attention library is not supported on MUSA for the moment.")
            return False
        try:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            gpu_name = torch.cuda.get_device_name(device)
            if "Turing" in gpu_name or "Tesla" in gpu_name or "T4" in gpu_name:
                return False
            else:
                from flash_attn import flash_attn_func
                from flash_attn import __version__

                floor = declared_floor("flash-attn")
                if floor is not None and not version_at_least(__version__, floor):
                    raise ImportError(f"install flash_attn >= {floor}")
                return True
        except ImportError:
            return False

    def _check_flash_attn_3(self):
        try:
            from flash_attn_interface import flash_attn_func as flash3_attn_func

            return True
        except:
            return False

    def _check_flash_attn_4(self):
        try:
            from flash_attn.cute import interface as flash_cute

            return True
        except:
            return False

    def check_long_ctx_attn(self):
        if not (torch.cuda.is_available() or _is_npu()):
            return False
        try:
            from yunchang import LongContextAttention

            return True
        except ImportError:
            # Each caller raises an error that names the feature that needs yunchang.
            return False

    def check_diffusers_version(self):
        if version.parse(version.parse(diffusers.__version__).base_version) < version.parse("0.30.0"):
            raise RuntimeError(
                f"Diffusers version: {version.parse(version.parse(diffusers.__version__).base_version)} is not supported,"
                f"please upgrade to version > 0.30.0"
            )
        return version.parse(version.parse(diffusers.__version__).base_version)

    def check_npu_flash_attn(self):
        if not _is_npu():
            return False
        try:
            import torch_npu

            return hasattr(torch_npu, "npu_fused_infer_attention_score")
        except ImportError:
            return False

    def get_packages_info(self):
        return self.packages_info

    def _on_mi3xx(self):
        device = torch.cuda.current_device()
        gcn_arch_name = torch.cuda.get_device_properties(device).gcnArchName
        return any(arch in gcn_arch_name for arch in ["gfx950", "gfx942"])

    def _on_rdna4(self):
        device = torch.cuda.current_device()
        gcn_arch_name = torch.cuda.get_device_properties(device).gcnArchName
        return any(arch in gcn_arch_name for arch in ["gfx1200", "gfx1201"])

    def _on_gfx1250(self):
        device = torch.cuda.current_device()
        gcn_arch_name = torch.cuda.get_device_properties(device).gcnArchName
        return "gfx1250" in gcn_arch_name


PACKAGES_CHECKER = PackagesEnvChecker()
_TORCH_GROUPNORM = torch.nn.GroupNorm


def bind_group_norm(use_aiter: bool) -> None:
    """Bind the GroupNorm class that the modules built after this one use.

    AITER's kernel is the faster of the two run eagerly, so a run takes it
    unless it needs the torch class: DistVAE identifies the layers to shard by
    that type, and AITER's is an opaque custom op that Inductor cannot fuse
    across.  A caller settles this before it builds its model, because rebinding
    the class leaves the modules that exist already on the implementation they
    were built with.

    Asking for AITER off ROCm, or without AITER installed, keeps torch's.
    """
    if not use_aiter:
        torch.nn.GroupNorm = _TORCH_GROUPNORM
        return
    if not _is_hip() or not PACKAGES_CHECKER.packages_info.get("has_aiter", False):
        return
    from xfuser.core.utils.aiter_imports import load_aiter

    GroupNorm = getattr(load_aiter("aiter.ops.groupnorm"), "GroupNorm", None)
    if GroupNorm is None:
        logger.warning(
            "Using AITER but AITER GroupNorm is not available, please update AITER. "
            "Defaulting to torch GroupNorm implementation"
        )
        return
    torch.nn.GroupNorm = GroupNorm
    logger.info("Using AITER GroupNorm as torch.nn.GroupNorm")


def __getattr__(name):
    # lazy evaluation of environment variables
    if name in environment_variables:
        return environment_variables[name]()
    if name in variables:
        return variables[name]()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return list(environment_variables.keys())
