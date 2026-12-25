"""FP32, layer-streamed diagnostics on saved validation tokens (no model training)."""
import argparse
import time
import platform
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM
from .experiment_utils import read, write, sha256, checkpoint_files, identity
from .experiment import code_record
from .metrics import streamed_pair, summarize


def run(root, stage, count, lengths, device, source_kind="trained"):
    root = Path(root)
    if source_kind not in ("trained", "official"):
        raise ValueError("Unknown whitebox source kind")
    inputs = root / "official" if source_kind == "official" else root
    output = root / ("whitebox_official" if source_kind == "official" else "whitebox") / stage
    output.mkdir(parents=True, exist_ok=True)
    p = read(root / "experiment-plan.json")
    manifest = read(root / "data/manifest.json")
    if sha256(root/"data/validation.bin") != manifest["validation"]["sha256"]:
        raise ValueError("Validation tokens changed after preparation.")
    source_path, target_path = inputs / "source/final", inputs / "initializations" / stage
    hashes = {role: {f.name:sha256(f) for f in checkpoint_files(path)}
              for role,path in (("source",source_path),("target",target_path))}
    request = dict(stage=stage, source_kind=source_kind, count=count, lengths=lengths, dtype="float32", attention="eager",
                   source=str(source_path.resolve()), target=str(target_path.resolve()),
                   model_hashes=hashes, data_hash=manifest["validation"]["sha256"],
                   code_hash=code_record()["code_hash"], paired_prefixes=True)
    signature = identity(request)
    marker = output / "complete.json"
    if marker.exists():
        info = read(marker)
        if info["signature"] != signature:
            raise ValueError("Whitebox inputs changed; do not reuse this directory.")
        for name,digest in info["files"].items():
            if sha256(output/name) != digest:
                raise ValueError("Whitebox result changed.")
        return
    if count > p["validation_sequences"] or max(lengths) > p["sequence_length"] or min(lengths) < 2:
        raise ValueError("Requested diagnostic tokens exceed the validation stream.")
    write(output/"request.json", request)
    write(output/"hardware.json",dict(hostname=platform.node(),device=device,
          device_name=torch.cuda.get_device_name(torch.device(device)) if str(device).startswith('cuda') else 'CPU test',
          torch_version=torch.__version__,cuda_version=torch.version.cuda))
    began = time.monotonic()
    source = AutoModelForCausalLM.from_pretrained(source_path, torch_dtype=torch.float32,
        low_cpu_mem_usage=True, local_files_only=True, attn_implementation="eager").cpu().eval()
    target = AutoModelForCausalLM.from_pretrained(target_path, torch_dtype=torch.float32,
        low_cpu_mem_usage=True, local_files_only=True, attn_implementation="eager").cpu().eval()
    for key in ("num_hidden_layers", "num_attention_heads", "num_key_value_heads", "vocab_size"):
        if getattr(source.config,key) != getattr(target.config,key):
            raise ValueError(f"Incompatible {key}.")
    mode = target.config.ropa_expansion["expansion_mode"]
    tokens = np.memmap(root/"data/validation.bin",dtype="<u4",mode="r")
    files = []
    for length in lengths:
        folder = output / f"length-{length}"
        folder.mkdir(exist_ok=True)
        modules, heads, losses, saved_tokens = [], [], [], []
        for i in range(count):
            ids = torch.tensor(np.array(tokens[i*p["sequence_length"]:i*p["sequence_length"]+length],dtype=np.int64))[None]
            rows, cells, logits = streamed_pair(source,target,ids,torch.device(device),mode=mode,matched_input=True)
            for row in rows+cells:
                row["sequence"] = i
            modules.extend(rows)
            heads.extend(cells)
            sl,tl = [float(F.cross_entropy(x[:,:-1].reshape(-1,x.shape[-1]),ids[:,1:].reshape(-1))) for x in logits]
            losses.append(dict(sequence=i,source_loss=sl,target_loss=tl,loss_delta=tl-sl))
            saved_tokens.append(ids[0].tolist())
            print(f"{stage}: L={length}, sequence {i+1}/{count}, source={sl:.6f}, target={tl:.6f}",flush=True)
            del logits
        values = dict(modules=modules,heads=heads,losses=losses,tokens=saved_tokens,
                      summary=summarize(modules,heads,losses,source.config.num_hidden_layers))
        for name,value in values.items():
            path=folder/f"{name}.json"
            write(path,value)
            files.append(path)
    write(marker,dict(signature=signature,files={str(f.relative_to(output)):sha256(f) for f in files},
                      wall_seconds=time.monotonic()-began, precision="FP32; not training BF16"))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,required=True)
    ap.add_argument("--stage",choices=["cloning","zero_padding","ropa"],required=True)
    ap.add_argument("--sequences",type=int,default=8)
    ap.add_argument("--lengths",type=int,nargs="+",default=[8,1024])
    ap.add_argument("--device",default="cuda:0")
    ap.add_argument("--source-kind",choices=["trained","official"],default="trained")
    args=ap.parse_args()
    run(args.root,args.stage,args.sequences,args.lengths,args.device,args.source_kind)


if __name__ == "__main__":
    main()
