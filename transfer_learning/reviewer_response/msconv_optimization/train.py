"""Repeat the validated MSConv training recipe for a specified seed."""
import argparse
import json
import pickle
from pathlib import Path

import identity_study as study


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,default=3000)
    parser.add_argument("--epochs",type=int,default=20)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    if args.epochs<1:
        parser.error("epochs must be positive")
    args.output.mkdir(parents=True,exist_ok=False)
    study.torch.set_num_threads(2)
    root = study.experiment.ROOT
    functions = study.api.load_notebook_functions(json.loads((root/"transfer.ipynb").read_text()))
    cfg = functions["ModelCfg"](batch_size=512)
    with (root/"time_series_dict.pkl").open("rb") as f:
        values = pickle.load(f)["S.DO FACÃO"]
    loader,x,y = functions["make_loaders_from_1d"](values,50,5,512)
    row = study.trial(cfg,"optimizer_ready",args.seed,args.epochs,loader,x,y,args.output,"trained")
    (args.output/"result.json").write_text(json.dumps(row,indent=2)+"\n")


if __name__=="__main__":
    main()
