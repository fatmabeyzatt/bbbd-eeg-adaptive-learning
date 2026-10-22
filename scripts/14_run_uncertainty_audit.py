"""Plan or run the read-only calibrated-LR uncertainty audit."""
import argparse,json,sys
from bbbd_eeg.config import load_config
from bbbd_eeg.evaluation_checkpoint import CorruptCheckpointError,SignatureMismatchError
from bbbd_eeg.uncertainty_audit import run_audit,validate_plan
def main()->int:
    parser=argparse.ArgumentParser();parser.add_argument("--config",default="configs/default.yaml");mode=parser.add_mutually_exclusive_group(required=True);mode.add_argument("--plan",action="store_true");mode.add_argument("--confirm-analysis",action="store_true");args=parser.parse_args()
    try: result=validate_plan(load_config(args.config)) if args.plan else run_audit(load_config(args.config),True)
    except (OSError,KeyError,TypeError,ValueError,RuntimeError,CorruptCheckpointError,SignatureMismatchError) as error:parser.exit(1,f"HATA: {error}\n")
    print(json.dumps(result,ensure_ascii=False,sort_keys=True));return 0
if __name__=="__main__":raise SystemExit(main())
