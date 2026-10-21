"""Flag SR-BH requests labelled Normal that carry obvious attack or scanner signatures.

The rules are fixed signatures chosen before looking at any model output. They are applied
to the request text only. A rule's hit rate among labelled attacks shows it targets attack
traffic; its hits among labelled Normal requests are the suspected label errors.
Usage: python srbh_flag.py PREP_DIR   -> PREP_DIR/flags.parquet, PREP_DIR/flags_report.json
"""
import sys, json, re
from pathlib import Path
import pandas as pd

RULES = {
    "zap_marker": r"owasp\.org|zaproxy|\bzap\b",
    "scanner_user_agent": r"user-agent:[^\n]*(sqlmap|nikto|nmap|masscan|zgrab|dirbuster|gobuster|wpscan|acunetix|nessus|openvas|w3af|burp|nuclei|wfuzz|ffuf)",
    "null_byte": r"%00|\\x00",
    "trace_track_method": r"^(trace|track) ",
    "path_traversal": r"\.\./|\.\.%2f|%2e%2e|\.\.\\\\|%252e%252e",
    "sensitive_file": r"/etc/passwd|/etc/shadow|win\.ini|boot\.ini|/proc/self|wp-config\.php\.|\.env\b|\.git/|\.svn/|\.htaccess|\.htpasswd",
    "backup_file_probe": r"copy%20of|%20-%20copy|\.(bak|old|orig|save|swp|tmp)(\?|\s|$)|~(\?|\s|$)",
    "sql_injection": r"union(\s|%20|\+|/\*\*/)+(all(\s|%20|\+)+)?select|(\s|%20|')or(\s|%20|\+)+\d+=\d+|sleep\(\d|benchmark\(|waitfor(\s|%20)+delay|information_schema",
    "xss": r"<script|%3cscript|javascript:|onerror=|onload=|alert\(|%3csvg",
    "command_injection": r"(;|%3b|\||%7c)(\s|%20)*(cat|id|whoami|uname|wget|curl|nc|bash|sh)\b|\$\(|`[^`]+`",
    "crlf_injection": r"%0d%0a|%0a|%0d",
}
COMPILED = {k: re.compile(v, re.I | re.M) for k, v in RULES.items()}

prep = Path(sys.argv[1])
df = pd.read_parquet(prep / "requests.parquet")
hits = pd.DataFrame({k: df["text"].str.contains(rx) for k, rx in COMPILED.items()})
df["flag_any"] = hits.any(axis=1)
rep = {"rules": RULES}
rep["rule_hit_rate"] = {
    k: {"labelled_attack": float(hits.loc[df.y == 1, k].mean()), "labelled_normal": float(hits.loc[df.y == 0, k].mean()),
        "normal_hits": int(hits.loc[df.y == 0, k].sum())} for k in RULES}
rep["any_rule"] = {"labelled_attack": float(df.loc[df.y == 1, "flag_any"].mean()),
                   "labelled_normal": float(df.loc[df.y == 0, "flag_any"].mean())}
suspect = (df.y == 0) & df["flag_any"]
for s in ("split_random", "split_time"):
    rep[f"suspect_normal_by_{s}"] = df[suspect][s].value_counts().to_dict()
    rep[f"normal_by_{s}"] = df[df.y == 0][s].value_counts().to_dict()
rep["suspect_normal_by_day"] = df[suspect]["day"].value_counts().sort_index().to_dict()
rep["examples"] = {k: df.loc[(df.y == 0) & hits[k], "text"].head(3).str.slice(0, 200).tolist() for k in RULES}
pd.DataFrame({"suspect_normal": suspect}).to_parquet(prep / "flags.parquet", index=False)
(prep / "flags_report.json").write_text(json.dumps(rep, indent=2))
print(json.dumps({k: v for k, v in rep.items() if k != "examples"}, indent=1))
for k, ex in rep["examples"].items():
    print("\n##", k)
    for e in ex:
        print("  ", e.replace("\n", " || "))
