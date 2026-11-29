"""Make the original accessibility-text responses easier to read while retaining the raw captures."""
from pathlib import Path
import json
import re
import sys

HERE=Path(__file__).resolve().parent


def value(text):
    s=text.strip()
    if len(s)>=2 and s[0]==s[-1]=='"':
        try:return json.loads(s)
        except ValueError:return s[1:-1]
    if len(s)>=2 and s[0]==s[-1]=="'":return s[1:-1].replace("''","'")
    return s


def node(text):
    s=text.strip()
    if s.startswith("'") and s.endswith("':"):return s[1:-2].replace("''","'")+":"
    return value(s)


def parse(raw):
    lines=[]
    for line in raw.splitlines():
        match=re.match(r"^(\s*)- (.*)$",line)
        if match:lines.append((len(match.group(1)),node(match.group(2))))
    return lines


def accessible_name(s,role):
    match=re.match(r"^"+role+r' "(.*)"(?: \[.*\])?:?$',s)
    return match.group(1) if match else ""


def inline(head,children):
    parts=[]
    for tag in [head,*[s for _,s in children]]:
        match=re.match(r"^(?:paragraph|listitem|text|strong|emphasis|code|math|superscript|subscript|generic)\s*:\s*(.*)$",tag)
        if match and match.group(1):
            parts.append(value(match.group(1)))
        elif tag.startswith("link "):
            name=accessible_name(tag,"link")
            if name:parts.append(name)
    return re.sub(r"\s+([,.;:?!%)])",r"\1"," ".join(str(s) for s in parts)).replace("( ","(").strip()


def render(raw):
    lines=parse(raw)
    out=[];i=0
    while i<len(lines):
        level,label=lines[i]
        j=i+1
        while j<len(lines) and lines[j][0]>level:j+=1
        if label.startswith("heading "):
            title=accessible_name(label,"heading")
            if title and title!="ChatGPT said:":
                found=re.search(r"\[level=(\d+)\]",label)
                out.append("#"*min(5,int(found.group(1)) if found else 2)+" "+title+"\n")
        elif label.startswith(("paragraph:","listitem:")):
            text=inline(label,lines[i+1:j])
            if text:out.append(("- " if label.startswith("listitem") else "")+text+"\n")
            i=j;continue
        elif label.startswith("row "):
            cells=[accessible_name(s,"cell") or accessible_name(s,"columnheader") for n,s in lines[i+1:j] if n==level+2]
            if cells and all(cells):
                table="| "+" | ".join(v.replace("|","\\|") for v in cells)+" |"
                out.append(table)
                if any(s.startswith("columnheader") for _,s in lines[i+1:j]):out.append("| "+" | ".join("---" for _ in cells)+" |")
            i=j;continue
        i+=1
    return "\n".join(out).replace(" |\n##"," |\n\n##").strip()+"\n"


def main(prefix):
    receipt=json.loads((HERE/(prefix+"_RECEIPT.json")).read_bytes())
    src=HERE/receipt["answer_file"]
    raw=src.read_text("utf-8")
    body=render(raw) if receipt["capture_format"]=="assistant_accessibility_tree" else raw
    assert len(body)>min(900,len(raw)*.35),len(body)
    name=prefix+"_READABLE.md"
    header="This text rendering was made from the saved reply. Selected text and table cells are laid out for reading. [Exact capture]("+src.name+")\n\n"
    blob=(header+body).encode()
    dest=HERE/name
    if dest.exists():assert dest.read_bytes()==blob
    else:
        with dest.open("xb") as stream:stream.write(blob)
    print(name,len(blob))

if __name__=="__main__":main(sys.argv[1])
