"""Private, offline source-only review bundles and bounded QC receipt validation.

Run the renderer on approved research storage. Generated HTML contains source
text and is private; only this generic renderer and synthetic tests enter Git.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path

from schema_study.semantics.semantic_evaluation import stable_hash
from schema_study.semantics.semantic_source_qc import QC_PROTOCOL

VERSION = "private-source-review/1"
LOCALISATION_CHECKS = ["source_offsets", "entity_mentions", "all_relevant_findings",
                       "negation_and_epistemic", "conditions_and_attribution"]
DECOMPOSITION_CHECKS = ["source_offsets", "biomedical_meaning", "atomicity_and_relevance",
                        "negation_and_epistemic", "conditions_and_attribution",
                        "entity_masking", "duplicates"]


def _span(source, start, end, quotation=None):
    if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(source):
        raise ValueError("Invalid Unicode character offsets")
    if quotation is not None and quotation != source[start:end]:
        raise ValueError("Quotation differs from the original source")


def _digest_bundle(bundle):
    return stable_hash({k: v for k, v in bundle.items() if k != "bundle_hash"})


def build_review_bundle(sample, cases, *, parsed_population=None,
                        preselected_decomposition_keys=None,
                        source_availability_shortfall_reason=None):
    """Bind the unchanged sample to source-only data; never select new cases.

    ``cases`` follows sample candidate order. Each record has exactly
    candidate_id, source_version, source_text, entities, localisation and
    decompositions; optional synthetic flags only. Entities use the locator's
    role/identity/mentions structure. Localisation and decomposition values are
    existing parser outputs, not new model calls. None localisations are pending.
    The optional population is used solely to bind the original QC receipt.
    """
    if sample.get("protocol") != QC_PROTOCOL:
        raise ValueError("Existing source-review protocol required")
    ids = sample["candidate_ids"]
    if not ids or len(ids) > 40 or len(ids) != len(set(ids)):
        raise ValueError("One unchanged bounded localisation sample required")
    if [c["candidate_id"] for c in cases] != ids:
        raise ValueError("Do not reorder, replace or expand the fixed source sample")
    selected = list(preselected_decomposition_keys or [])
    if len(selected) > 40 or len(set(selected)) != len(selected):
        raise ValueError("Bounded unique decomposition sample required")
    population = None if parsed_population is None else list(parsed_population)
    population_hash = None
    if population is not None:
        keys = [p["decomposition_key"] for p in population]
        if len(keys) != len(set(keys)) or not set(selected) <= set(keys):
            raise ValueError("Decomposition review does not match population")
        population_hash = stable_hash(sorted((p["decomposition_key"], stable_hash(p)) for p in population))
    elif selected:
        raise ValueError("Selected decompositions require their bound population")
    normalized = []
    seen = {}
    for case in cases:
        required = {"candidate_id", "source_version", "source_text", "entities", "localisation", "decompositions"}
        if not required <= set(case) or set(case) - required - {"synthetic"}:
            raise ValueError("Source-only case fields required; no extraction performance")
        c = copy.deepcopy(case)
        source = c["source_text"]
        if not isinstance(source, str) or not source or not c["source_version"]:
            raise ValueError("Exact source and identity required")
        if [e["role"] for e in c["entities"]] != ["a", "b"]:
            raise ValueError("Both target entities required")
        for entity in c["entities"]:
            if set(entity) != {"role", "identity", "mentions"} or not entity["mentions"]:
                raise ValueError("Exact entity mention correspondence required")
            for mention in entity["mentions"]:
                if set(mention) != {"start", "end", "text"}:
                    raise ValueError("Unexpected entity mention fields")
                _span(source, mention["start"], mention["end"], mention["text"])
        c["source_hash"] = stable_hash(source)
        loc = c["localisation"]
        if loc is not None:
            if loc.get("source_hash") != c["source_hash"]:
                raise ValueError("Localisation source identity differs")
            for finding in loc.get("findings", []):
                if finding["candidate_id"] != c["candidate_id"] or finding["source_version"] != c["source_version"]:
                    raise ValueError("Foreign finding")
                for start, end in finding["spans"]:
                    _span(source, start, end)
        for decomposition in c["decompositions"]:
            key = decomposition["decomposition_key"]
            if key in seen or key not in selected:
                raise ValueError("Only preselected source decompositions may be shown")
            if decomposition["source_hash"] != c["source_hash"] or decomposition["occurrence"]["candidate_id"] != c["candidate_id"]:
                raise ValueError("Foreign decomposition source")
            for atom in decomposition.get("atoms", []):
                for span in atom["source_spans"]:
                    _span(source, span["start"], span["end"], span["quotation"])
                for mention in atom.get("entity_mentions", []):
                    _span(atom["text"], mention["start"], mention["end"], mention["quotation"])
            seen[key] = decomposition
        normalized.append(c)
    if set(seen) != set(selected):
        raise ValueError("Every preselected decomposition must remain visible")
    if population is not None:
        for record in population:
            if record["decomposition_key"] in seen and record != seen[record["decomposition_key"]]:
                raise ValueError("Displayed decomposition differs from bound population")
    bundle = {"version": VERSION, "private": True, "source_only": True,
              "sample_hash": stable_hash(sample), "source_frame_hash": sample["source_frame_hash"],
              "protocol_hash": stable_hash(QC_PROTOCOL), "cases": normalized,
              "population_hash": population_hash, "population_count": len(population) if population is not None else None,
              "preselected_decomposition_keys": selected,
              "preselected_keys_hash": stable_hash(sorted(selected)),
              "source_availability_shortfall_reason": source_availability_shortfall_reason,
              "human_review_completed": False,
              "localisation_checks": LOCALISATION_CHECKS, "decomposition_checks": DECOMPOSITION_CHECKS}
    bundle["bundle_hash"] = _digest_bundle(bundle)
    return bundle


def validate_review_decisions(bundle, decisions):
    """Return a receipt for existing freeze_after_sampled_qc, never infer consent.

    A browser-exported draft is not an acceptance. Missing, uncertain, rejected,
    pending or structurally incomplete items cannot produce an accepted receipt.
    """
    if bundle.get("bundle_hash") != _digest_bundle(bundle):
        raise ValueError("Review bundle changed")
    if decisions.get("version") != VERSION or decisions.get("bundle_hash") != bundle["bundle_hash"]:
        raise ValueError("Decisions belong to another review bundle")
    if decisions.get("sample_hash") != bundle["sample_hash"] or decisions.get("source_frame_hash") != bundle["source_frame_hash"]:
        raise ValueError("Review source/sample identity differs")
    if decisions.get("source_only") is not True or decisions.get("human_review_completed") is not True:
        raise ValueError("An actual completed source-only review is required")
    reviewer = decisions.get("reviewer")
    if not isinstance(reviewer, str) or not reviewer.strip() or decisions.get("systematic_failure") is not False:
        raise ValueError("Named reviewer and explicit absence of systematic failure required")
    expected = {}
    for case in bundle["cases"]:
        loc = case["localisation"]
        ready = bool(loc and loc.get("status") in {"located", "not_found"} and loc.get("complete") is True)
        expected["localisation:" + case["candidate_id"]] = (LOCALISATION_CHECKS, ready, case["source_hash"])
        for d in case["decompositions"]:
            ready = d["status"] == "complete" and bool(d.get("atoms")) and not any(a.get("semantic_duplicate_review_required") for a in d["atoms"])
            expected["decomposition:" + d["decomposition_key"]] = (DECOMPOSITION_CHECKS, ready, case["source_hash"])
    rows = decisions.get("items", [])
    actual = {r["item_id"]: r for r in rows}
    if len(actual) != len(rows) or set(actual) != set(expected):
        raise ValueError("All fixed review items must have exactly one decision")
    for key, (checks, ready, source_hash) in expected.items():
        row = actual[key]
        if not ready or row.get("decision") != "accept" or row.get("source_hash") != source_hash:
            raise ValueError("Pending/unavailable/rejected items cannot be accepted")
        if set(row.get("checks", {})) != set(checks) or not all(row["checks"][c] is True for c in checks):
            raise ValueError("Every source-quality criterion requires explicit review")
    selected = bundle["preselected_decomposition_keys"]
    if not selected or bundle["population_hash"] is None:
        raise ValueError("Decomposition sample/population is not ready for freezing")
    reason = bundle["source_availability_shortfall_reason"]
    if len(selected) < min(40, bundle["population_count"]) and not reason:
        raise ValueError("Availability shortfall must be documented without expanding review")
    return {"protocol_hash": bundle["protocol_hash"], "population_hash": bundle["population_hash"],
            "reviewer": reviewer.strip(), "source_only": True, "sample_review_passed": True,
            "systematic_failure": False, "preselected_decomposition_keys": selected,
            "reviewed_decomposition_keys": selected, "preselected_count": len(selected),
            "preselected_keys_hash": bundle["preselected_keys_hash"],
            "source_availability_shortfall_reason": reason,
            "review_bundle_hash": bundle["bundle_hash"], "review_decisions_hash": stable_hash(decisions),
            "localisation_reviewed_candidate_ids": [c["candidate_id"] for c in bundle["cases"]]}


def render_review_html(bundle):
    """Return standalone HTML with escaped JSON, no network, no automatic saves."""
    if bundle.get("bundle_hash") != _digest_bundle(bundle):
        raise ValueError("Review bundle changed")
    data = json.dumps(bundle, ensure_ascii=True).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    return _HTML.replace("__BUNDLE_JSON__", data)


def write_private_review(bundle, output):
    """Create an exclusive private artifact; do not overwrite an earlier review."""
    rendered = render_review_html(bundle)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(rendered)


_HTML = r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'none'; object-src 'none'; base-uri 'none'; form-action 'none'">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>私有来源质控</title>
<style>body{font:16px/1.6 system-ui,sans-serif;max-width:1150px;margin:auto;padding:24px;color:#172b37;background:#f7f9fa}h1,h2,h3{line-height:1.3}button,select,input,textarea{font:inherit;padding:8px;margin:4px}button{cursor:pointer}textarea{display:block;width:95%;min-height:70px}section,.panel{background:white;border:1px solid #ccd6db;border-radius:9px;padding:16px;margin:15px 0}.source{white-space:pre-wrap;line-height:1.9;overflow-wrap:anywhere}mark.a{background:#fff0a1}mark.b{background:#bfe9ff}mark.ab{background:#d9c5f7}.muted{color:#526571}.warn{color:#8b3716}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f0f3f5;padding:10px}label.check{display:block}nav{position:sticky;top:0;background:#f7f9fa;padding:6px;border-bottom:1px solid #aabac3}.tag{font-size:13px;border:1px solid #aabac3;border-radius:4px;padding:2px 5px}#status{font-weight:600}summary{cursor:pointer}small{overflow-wrap:anywhere}</style>
<h1>来源定位与原子分解质控</h1><p class="warn">私有研究材料：请仅在获准研究存储与访问环境中打开、保存和传递。此页面不联网，不自动保存，也不表示人工审查已完成。</p>
<p>只检查来源忠实度，不查看抽取条件、模型组或预测表现。字符区间为 Unicode 字符、从 0 开始、右端不含；标记 A 为黄色、B 为蓝色、重叠为紫色。</p>
<div class="panel"><label>审阅者 <input id="reviewer" placeholder="姓名或获准的审阅者标识"></label><label>是否发现系统性方法错误 <select id="systematic"><option value="unknown">尚未判断</option><option value="false">未发现</option><option value="true">发现：停止受影响范围</option></select></label><textarea id="systematic_reason" placeholder="系统性错误或范围限制的理由"></textarea><button id="draft">导出审阅草稿</button><button id="complete">导出完整审阅决定</button><label>继续已有草稿 <input type="file" id="import" accept="application/json"></label><p id="status" role="status"></p></div>
<nav><button id="prev">上一例</button><select id="case_select"></select><button id="next">下一例</button><span id="progress"></span></nav><main id="case"></main>
<details><summary>接收与停止规则</summary><p>定位必须完整保留全部相关 finding、否定、认识限定、条件、归属及跨句上下文；同现不代表 finding。原子必须忠实、最小可独立解释、来源偏移准确、遮蔽对应正确，不增加外部事实。所有适用检查须明确通过。发现系统性遗漏或错误时停止受影响范围，记录有界修正或缩小分析范围；不得按模型表现改分母，不自动扩样。pending/ambiguous/unavailable/incomplete 无法接受，不以失败结果填零。自动验收项目不称逐项人工验证。</p><p>导出的决定必须在 BP1 经身份与完整性验证后才能形成 QC 收据。页面不会冻结分母或启动任何模型。</p><small id="identity"></small></details>
<script id="bundle" type="application/json">__BUNDLE_JSON__</script>
<script>
'use strict';
const B=JSON.parse(document.getElementById('bundle').textContent), decisions={};let index=0;
const $=id=>document.getElementById(id), words={source_offsets:'原文引句与字符偏移准确',entity_mentions:'目标实体与精确 mentions 对应正确',all_relevant_findings:'全部相关 finding 与必要上下文均保留',negation_and_epistemic:'否定和认识限定保持完整',conditions_and_attribution:'条件、时间、群体与归属未丢失',biomedical_meaning:'生物医学含义忠实且无外部事实',atomicity_and_relevance:'原子可独立解释且与目标关系相关',entity_masking:'实体遮蔽对应正确且未补入名称知识',duplicates:'重复与代表原子处理正确'};
function el(tag,text,cls){const n=document.createElement(tag);if(text!==undefined)n.textContent=text;if(cls)n.className=cls;return n;}
function chars(s,a,b){return Array.from(s).slice(a,b).join('');}
function readyLoc(c){return !!(c.localisation&&['located','not_found'].includes(c.localisation.status)&&c.localisation.complete===true);}
function readyDec(d){return d.status==='complete'&&d.atoms.length>0&&!d.atoms.some(a=>a.semantic_duplicate_review_required);}
function items(){return B.cases.flatMap(c=>[{item_id:'localisation:'+c.candidate_id,source_hash:c.source_hash,checks:B.localisation_checks,ready:readyLoc(c)},...c.decompositions.map(d=>({item_id:'decomposition:'+d.decomposition_key,source_hash:c.source_hash,checks:B.decomposition_checks,ready:readyDec(d)}))]);}
function state(id,hash,checks){if(!decisions[id])decisions[id]={item_id:id,source_hash:hash,decision:'pending',checks:Object.fromEntries(checks.map(k=>[k,false])),reason:'',qualifier_notes:''};return decisions[id];}
function form(parent,id,hash,checks,ready){const value=state(id,hash,checks),box=el('section');box.append(el('h3','人工决定'));const select=el('select');for(const [key,label] of [['pending','待审'],['accept','接受'],['uncertain','不确定'],['reject','拒绝']]){const o=el('option',label);o.value=key;o.disabled=key==='accept'&&!ready;select.append(o);}select.value=value.decision;select.onchange=()=>{value.decision=select.value;progress();};box.append(select);if(!ready)box.append(el('p','尚无可接受的完整输出：可记录不确定或拒绝，不能接受。','warn'));for(const key of checks){const label=el('label',undefined,'check'),input=el('input');input.type='checkbox';input.checked=value.checks[key]===true;input.onchange=()=>{value.checks[key]=input.checked;progress();};label.append(input,document.createTextNode(words[key]));box.append(label);}const notes=el('textarea');notes.placeholder='限定信息记录：否定、认识限定、条件、归属或遮蔽问题；不自动推断这些标签';notes.value=value.qualifier_notes;notes.oninput=()=>value.qualifier_notes=notes.value;const reason=el('textarea');reason.placeholder='不确定/拒绝必须说明理由；接受时可补充说明';reason.value=value.reason;reason.oninput=()=>value.reason=reason.value;box.append(notes,reason);parent.append(box);}
function source(c){const p=el('div',undefined,'source'),spans=c.entities.flatMap(e=>e.mentions.map(m=>({...m,role:e.role}))),n=Array.from(c.source_text).length,bounds=[...new Set([0,n,...spans.flatMap(s=>[s.start,s.end])])].sort((a,b)=>a-b);for(let i=0;i<bounds.length-1;i++){const a=bounds[i],b=bounds[i+1],roles=[...new Set(spans.filter(s=>s.start<=a&&s.end>=b).map(s=>s.role))].sort().join('');const t=chars(c.source_text,a,b);if(roles){const m=el('mark',t,roles);m.title=`Entity ${roles.toUpperCase()} [${a}, ${b})`;p.append(m);}else p.append(document.createTextNode(t));}return p;}
function show(){const c=B.cases[index],root=$('case');root.replaceChildren();$('case_select').value=String(index);root.append(el('h2',`案例 ${index+1} / ${B.cases.length}`),el('small',`身份：${c.candidate_id} · 来源版本：${c.source_version}`));const ent=el('section');ent.append(el('h3','目标实体'));for(const e of c.entities){ent.append(el('p',`Entity ${e.role.toUpperCase()} — ${e.identity}`));for(const m of e.mentions)ent.append(el('p',`[${m.start}, ${m.end}) ${m.text}`,'muted'));}root.append(ent);const original=el('section');original.append(el('h3','原始标题与摘要（完整来源上下文）'),source(c));root.append(original);const loc=el('section');loc.append(el('h3','来源定位'));if(!c.localisation)loc.append(el('p','pending：尚未执行或尚无已绑定结果。','warn'));else{loc.append(el('p',`状态：${c.localisation.status}；完整性：${c.localisation.complete===true?'完整':'未完成'}`),el('p',c.localisation.reason||''));for(const f of c.localisation.findings||[]){loc.append(el('h3',`Finding ${f.finding_id}`),el('p',`范围：${f.status||'未记录'}`));for(const [a,b] of f.spans){loc.append(el('p',`原文区间 [${a}, ${b})`),el('blockquote',chars(c.source_text,a,b)));}}}form(loc,'localisation:'+c.candidate_id,c.source_hash,B.localisation_checks,readyLoc(c));root.append(loc);if(!c.decompositions.length)root.append(el('p','原子分解：尚无固定、可供审查的分解结果。未自动补样。','warn'));for(const d of c.decompositions){const section=el('section');section.append(el('h3','来源原子分解'),el('small',d.decomposition_key),el('p',`状态：${d.status}`));for(const a of d.atoms||[]){const atom=el('section');atom.append(el('h3',`原子 ${a.id} · ${a.component}`),el('p',a.text),el('p','实体遮蔽视图：'),el('pre',a.masked_text||'unavailable'),el('p',`代表原子：${a.representative}；重复待核：${a.semantic_duplicate_review_required===true}`));for(const s of a.source_spans)atom.append(el('p',`来源 [${s.start}, ${s.end})`),el('blockquote',s.quotation));for(const m of a.entity_mentions||[])atom.append(el('p',`原子内 Entity ${m.role.toUpperCase()} [${m.start}, ${m.end})：${m.quotation}`));section.append(atom);}form(section,'decomposition:'+d.decomposition_key,c.source_hash,B.decomposition_checks,readyDec(d));root.append(section);}progress();}
function progress(){const list=items(),done=list.filter(i=>{const d=decisions[i.item_id];return d&&d.decision!=='pending';}).length;$('progress').textContent=`已记录 ${done} / ${list.length} 项；尚未验证接收`;}
function exportData(complete){const list=items(),reviewer=$('reviewer').value.trim(),systematic=$('systematic').value;if(!reviewer)throw Error('请填写实际审阅者。');for(const i of list){const d=state(i.item_id,i.source_hash,i.checks);if(d.decision==='accept'&&(!i.ready||!i.checks.every(k=>d.checks[k]===true)))throw Error('接受项必须有完整结果且所有检查明确通过。');if(['uncertain','reject'].includes(d.decision)&&!d.reason.trim())throw Error('不确定或拒绝须填写理由。');}if(complete&&(systematic==='unknown'||list.some(i=>decisions[i.item_id].decision==='pending')))throw Error('完整审阅必须逐项记录并明确系统性错误判断。');if(systematic==='true'&&!$('systematic_reason').value.trim())throw Error('请说明系统性错误。');const result={version:B.version,bundle_hash:B.bundle_hash,sample_hash:B.sample_hash,source_frame_hash:B.source_frame_hash,reviewer,source_only:true,human_review_completed:complete,systematic_failure:systematic==='unknown'?null:systematic==='true',systematic_reason:$('systematic_reason').value,items:list.map(i=>decisions[i.item_id]),exported_at:new Date().toISOString(),acceptance_validated:false};const url=URL.createObjectURL(new Blob([JSON.stringify(result,null,2)],{type:'application/json'})),a=el('a');a.href=url;a.download=complete?'source_review_decisions.PRIVATE.json':'source_review_draft.PRIVATE.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);$('status').textContent='已导出；仅保存在获准研究存储。完整决定仍须在 BP1 验证，不等于已冻结分母。';}
function attempt(fn){try{fn();}catch(e){$('status').textContent=e.message;}}
$('draft').onclick=()=>attempt(()=>exportData(false));$('complete').onclick=()=>attempt(()=>exportData(true));$('prev').onclick=()=>{index=Math.max(0,index-1);show();};$('next').onclick=()=>{index=Math.min(B.cases.length-1,index+1);show();};for(let i=0;i<B.cases.length;i++){const o=el('option',`案例 ${i+1}`);o.value=String(i);$('case_select').append(o);}$('case_select').onchange=()=>{index=Number($('case_select').value);show();};
$('import').onchange=async event=>{try{const f=event.target.files[0];if(!f)return;const d=JSON.parse(await f.text());if(d.version!==B.version||d.bundle_hash!==B.bundle_hash||d.sample_hash!==B.sample_hash||d.source_frame_hash!==B.source_frame_hash)throw Error('草稿身份不匹配，未载入。');const expected=new Map(items().map(i=>[i.item_id,i]));if(!Array.isArray(d.items)||d.items.length!==expected.size||new Set(d.items.map(i=>i.item_id)).size!==expected.size)throw Error('草稿项目数不匹配。');for(const row of d.items){const i=expected.get(row.item_id);if(!i||row.source_hash!==i.source_hash||!['pending','accept','reject','uncertain'].includes(row.decision)||typeof row.reason!=='string'||typeof row.qualifier_notes!=='string'||Object.keys(row.checks||{}).sort().join()!==i.checks.slice().sort().join()||!i.checks.every(k=>typeof row.checks[k]==='boolean'))throw Error('草稿内容不匹配。');}for(const row of d.items)decisions[row.item_id]=row;$('reviewer').value=d.reviewer||'';$('systematic').value=d.systematic_failure===null?'unknown':String(d.systematic_failure);$('systematic_reason').value=d.systematic_reason||'';show();$('status').textContent='草稿已载入；未自动接受任何结果。';}catch(e){$('status').textContent=e.message;}};
$('identity').textContent=`Bundle ${B.bundle_hash} · sample ${B.sample_hash} · source ${B.source_frame_hash}`;show();
</script></html>'''


def main():
    parser = argparse.ArgumentParser(description="Render a private source-only review on approved storage")
    parser.add_argument("--input", type=Path, required=True, help="Private JSON with sample, cases and optional population fields")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inputs = json.loads(args.input.read_text())
    bundle = build_review_bundle(**inputs)
    write_private_review(bundle, args.output)
    print("PRIVATE_SOURCE_REVIEW_INTERFACE_READY; HUMAN_REVIEW_NOT_COMPLETED")


if __name__ == "__main__":
    main()
