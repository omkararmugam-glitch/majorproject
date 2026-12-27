"""Audit source files and indexed metadata without changing the library."""
from pathlib import Path
import gzip
import hashlib
import json
from urllib.parse import urlsplit

import pandas as pd
from gridmind_rag import solar_library as lib
from gridmind_rag.kb import cache_dir

catalog=pd.read_csv("kb/solar_library.csv").fillna("")
by_id=catalog.set_index("id").to_dict("index")
cache=cache_dir()
records=[]
with lib.connect() as db:
    integrity=db.execute("pragma quick_check").fetchone()[0]
    passages=db.execute("select count(*) from passages").fetchone()[0]
    for uid,raw in db.execute("select id,meta from docs"):
        meta=json.loads(raw)
        row=dict(id=uid,title=meta["title"],publisher=meta["publisher"],source_url=meta["source_url"],
                 sha256=meta["sha256"],catalog_matches=uid in by_id and all(
                     str(meta.get(k,""))==str(by_id[uid].get(k,"")) for k in ("title","source_url","sha256")))
        if uid.startswith("PMC"):
            path=cache/"solar_pmc"/(uid+".xml.gz")
            content=gzip.decompress(path.read_bytes()) if path.exists() else None
        else:
            path=cache/"docs"/(uid.lower()+".pdf")
            if not path.exists():path=cache/"docs"/(uid+".pdf")
            content=path.read_bytes() if path.exists() else None
        row["local_file_found"]=content is not None
        row["hash_matches"]=hashlib.sha256(content).hexdigest()==meta["sha256"] if content is not None else None
        row["url_has_host"]=bool(urlsplit(meta["source_url"]).hostname)
        records.append(row)
    orphans=db.execute("select count(*) from locations l left join docs d on d.id=l.id where d.id is null").fetchone()[0]
result=pd.DataFrame(records)
out=Path("../RAG-Audit")
result.to_csv(out/"document_checks.csv",index=False)
summary=dict(documents=len(result),passages=passages,integrity=integrity,orphan_links=orphans,
             distinct_catalog_hashes=int(catalog.sha256.nunique()),metadata_matches=int(result.catalog_matches.sum()),
             source_files_found=int(result.local_file_found.sum()),hash_matches=int(result.hash_matches.sum()),
             source_hash_mismatches=int(result.hash_matches.eq(False).sum()),
             all_source_urls_have_hosts=bool(result.url_has_host.all()))
(out/"document_summary.json").write_text(json.dumps(summary,indent=2))
print(summary)

