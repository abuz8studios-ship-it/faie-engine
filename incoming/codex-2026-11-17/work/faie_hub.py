"""Public Hugging Face model discovery for FAIE. Resolves metadata without pulling weights."""
import argparse
import json

from huggingface_hub import HfApi


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["search", "inspect"])
    parser.add_argument("query")
    args = parser.parse_args()
    api = HfApi(endpoint="https://huggingface.co", token=False, library_name="faie")
    if args.action == "search":
        rows = [dict(repo=m.id, task=m.pipeline_tag, library=m.library_name)
                for m in api.list_models(search=args.query, limit=20)]
    else:
        m = api.model_info(args.query)
        rows = dict(repo=m.id, revision=m.sha, task=m.pipeline_tag, library=m.library_name,
                    files=[item.rfilename for item in m.siblings])
    print(json.dumps(rows, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
