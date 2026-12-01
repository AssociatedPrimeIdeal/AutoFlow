'''Portable, offline batch review built from the canonical case results.'''
from hashlib import sha256
from html import escape
import math
import os
from pathlib import Path
import re
import tempfile
from urllib.parse import quote

from .report_brand import penguin_uri


_STYLE = ''':root{color-scheme:light;font:14px/1.45 system-ui,sans-serif;color:#192e41;background:#f4f7fa}
*{box-sizing:border-box}[hidden]{display:none!important}body{margin:0}a{color:#145eab}button,input,select{font:inherit}
:focus-visible{outline:2px solid #267dcc;outline-offset:2px}
.layout{display:grid;grid-template-columns:minmax(235px,280px) minmax(0,1fr);min-height:100dvh}
aside{display:flex;flex-direction:column;min-height:0;height:100dvh;position:sticky;top:0;background:#fff;border-right:1px solid #dce5ee}
.sidebar-header{padding:18px 16px 12px;border-bottom:1px solid #e1e9f0}
h1{font-size:21px;letter-spacing:-.025em;margin:0 0 12px;display:flex;align-items:center;gap:8px}.brand-icon{width:30px;height:30px;object-fit:contain}.filters{display:grid;grid-template-columns:1fr 1fr;gap:8px}
label{display:grid;gap:3px;min-width:0;color:#53687a;font-size:12px;font-weight:650}
.search,.review-filter{grid-column:1/-1}input,select{min-width:0;width:100%;border:1px solid #bfcfdc;background:white;color:#192e41;border-radius:6px;padding:7px 8px}
#visible{display:block;margin:9px 0 0;font-size:12px;color:#53687a}
#cases{list-style:none;padding:6px;margin:0;overflow:auto;scrollbar-width:thin}
#cases li{margin:1px 0;border-radius:7px;padding:0}
#cases a.case,#cases button.case{display:block;width:100%;padding:9px 10px;border:1px solid transparent;border-radius:7px;background:white;text-align:left;text-decoration:none;color:#192e41;cursor:pointer}
#cases .case:hover{background:#f1f6fb}#cases .case[aria-current=true]{background:#e7f2fe;border-color:#bdd9f5;color:#145895}
.name{font-weight:650;overflow-wrap:anywhere;display:block}.meta{display:block;color:#53687a;font-size:12px;margin-top:3px}
.review-badge,.plane-change-badge{display:inline-block;margin-top:4px;padding:0 6px;border-radius:4px;font-size:12px;font-weight:650}
.plane-change-badge{margin-left:4px;background:#fff0d2;color:#6e4500}
.review-badge[data-decision=pass],.review-actions button[data-decision=pass][aria-pressed=true]{background:#e4f4eb;color:#21603d;border-color:#a8d5bc}
.review-badge[data-decision=fail],.review-actions button[data-decision=fail][aria-pressed=true]{background:#fbeae8;color:#942e31;border-color:#e7b4b0}
.case-review{padding:7px 10px 10px;border:1px solid #dce5ee;border-top:0;border-radius:0 0 7px 7px}
.review-actions{display:flex;gap:6px}.review-actions button{cursor:pointer;border:1px solid #cbd9e7;border-radius:5px;background:#fff;color:#192e41;padding:4px 9px;font-size:12px}
#review-comment-label{margin-top:7px}#review-comment{width:100%;min-height:50px;resize:vertical;padding:6px;border:1px solid #bfcfdc;border-radius:5px;color:#192e41;font:inherit;font-size:13px}
#review-storage-note{margin:6px 0 0;font-size:12px;color:#862b33}
.side-foot{margin-top:auto;padding:9px 16px;border-top:1px solid #e1e9f0;font-size:12px}
.viewer{min-width:0;display:flex;flex-direction:column;height:100dvh}
.viewer-header{background:#fff;display:flex;justify-content:space-between;align-items:center;gap:10px;padding:9px 16px;border-bottom:1px solid #dce5ee}
.viewer-header strong{overflow-wrap:anywhere}.viewer-header a{white-space:nowrap}
.case-nav{display:flex;align-items:center;gap:6px}.case-nav button{border:1px solid #cbd9e7;border-radius:5px;background:white;color:#192e41;padding:2px 8px;cursor:pointer}.case-nav button:disabled{opacity:.4;cursor:default}iframe{border:0;display:block;width:100%;flex:1;min-height:0}
#empty{padding:36px 24px;max-width:760px}#empty p{color:#53687a;overflow-wrap:anywhere;white-space:pre-wrap}
@media(max-width:720px){.layout{grid-template-columns:1fr}aside{height:36dvh;position:static;border-right:0;border-bottom:1px solid #dce5ee}.sidebar-header{padding:10px 12px 7px}h1{margin-bottom:6px}.viewer{height:64dvh}.side-foot{display:none}}'''
_SCRIPT = '''const cases=[...document.querySelectorAll('#cases li')];
const search=document.getElementById('search'),anatomy=document.getElementById('anatomy'),center=document.getElementById('center');
const reviewFilter=document.getElementById('review-filter');
const frame=document.getElementById('report'),empty=document.getElementById('empty'),standalone=document.getElementById('standalone');
const title=document.getElementById('selected-case'),links=document.getElementById('case-links');
const previous=document.getElementById('previous-case'),next=document.getElementById('next-case');
let selected=null;
const reviewPanel=document.getElementById('case-review'),reviewActions=reviewPanel.querySelectorAll('[data-decision]');
const commentLabel=document.getElementById('review-comment-label'),comment=document.getElementById('review-comment');
const storageNote=document.getElementById('review-storage-note');
const reviewSession=document.body.dataset.reviewSession;
const reviewPrefix='autoflow.batch-case-review.v1:'+location.pathname+':'+(reviewSession?encodeURIComponent(reviewSession)+':':'');
let persistent=true;
function storedReview(item){
 if(persistent){
  try{
   const value=JSON.parse(localStorage.getItem(reviewPrefix+item.dataset.reviewKey));
   return {
    decision:['pass','fail'].includes(value?.decision)?value.decision:'',
    comment:typeof value?.comment==='string'?value.comment:'',
    planeRevision:typeof value?.planeRevision==='string'?value.planeRevision:''
   };
  }catch(error){
   if(!(error instanceof SyntaxError))persistent=false;
  }
 }
 return {decision:'',comment:'',planeRevision:''};
}
const reviews=new Map(cases.map(item=>[item,storedReview(item)]));
function updateBadge(item){
 const review=reviews.get(item),decision=review.decision,badge=item.querySelector('.review-badge');
 const revision=item.dataset.planeRevision;
 item.querySelector('.plane-change-badge').hidden=decision!=='pass'||!revision||review.planeRevision===revision;
 badge.hidden=!decision;
 badge.dataset.decision=decision;
 badge.textContent=decision==='pass'?'Pass':decision==='fail'?'Not passed':'';
}
function showReview(item){
 reviewPanel.hidden=!item;
 if(!item)return;
 if(reviewPanel.parentNode!==item)item.append(reviewPanel);
 const review=reviews.get(item);
 reviewActions.forEach(button=>button.setAttribute('aria-pressed',String(button.dataset.decision===review.decision)));
 commentLabel.hidden=review.decision!=='fail';
 comment.value=review.comment;
 storageNote.hidden=persistent;
}
function saveReview(item,review){
 reviews.set(item,review);
 if(persistent){
  try{
   localStorage.setItem(reviewPrefix+item.dataset.reviewKey,JSON.stringify(review));
  }catch(error){
   persistent=false;
  }
 }
 storageNote.hidden=persistent;
 updateBadge(item);
}
cases.forEach(updateBadge);
function decideCase(requested,toggle=false){
 if(!selected)return;
 const review=reviews.get(selected),revision=selected.dataset.planeRevision;
 const rechecking=requested==='pass'&&revision&&review.planeRevision!==revision;
 const decision=toggle&&review.decision===requested&&!rechecking?'':requested;
 saveReview(selected,{...review,decision,planeRevision:decision==='pass'?revision:review.planeRevision});
 showReview(selected);
 filter({advance:decision==='pass'});
}
reviewActions.forEach(button=>button.onclick=()=>decideCase(button.dataset.decision,true));
comment.addEventListener('input',()=>{
 if(selected)saveReview(selected,{...reviews.get(selected),comment:comment.value});
});
const visibleCases=()=>cases.filter(item=>!item.hidden);
function adjacent(direction){
 const visible=visibleCases(),index=visible.indexOf(selected);
 return index<0?visible[direction>0?0:visible.length-1]:visible[index+direction];
}
function updateNavigation(){
 previous.disabled=!adjacent(-1);
 next.disabled=!adjacent(1);
}
function focusCase(item){
 selectCase(item);
 item.querySelector('.case').focus({preventScroll:true});
}
function moveCase(direction){
 const item=adjacent(direction);
 if(item)focusCase(item);
}
function selectCase(item){
 selected=item||null;
 for(const row of cases)row.querySelector('.case').removeAttribute('aria-current');
 if(item)item.querySelector('.case').setAttribute('aria-current','true');
 title.textContent=item?.dataset.case||'Select a case';
 const report=item?.querySelector('a.case');
 frame.hidden=!report;
 standalone.hidden=!report;
 empty.hidden=!!report;
 links.replaceChildren();
 if(report){
  const url=new URL(report.href);
  url.hash='review';
  if(frame.src!==url.href)frame.src=url.href;
  frame.title=item.dataset.case+' QC report';
  standalone.href=url.href;
 }else{
  frame.removeAttribute('src');
  document.getElementById('empty-heading').textContent=item?'Case report unavailable':'Select a case';
  document.getElementById('case-note').textContent=item?.dataset.detail||'';
  for(const link of item?.querySelectorAll('.case-outputs a')||[])links.append(link.cloneNode(true),' ');
 }
 showReview(item);
 if(item)item.scrollIntoView({block:'nearest'});
 updateNavigation();
}
function filter({advance=false}={}){
 const tokens=search.value.toLocaleLowerCase().trim().split(/\\s+/).filter(Boolean);
 let visible=0;
 for(const item of cases){
  const value=(item.dataset.case+' '+item.dataset.anatomy+' '+item.dataset.center+' '+item.dataset.detail).toLocaleLowerCase();
  const noPass=reviews.get(item).decision!=='pass',pathChanged=item.dataset.planePathChanged==='true';
  const reviewMatch={'':true,'no-pass':noPass,'path-changed':pathChanged,'either':noPass||pathChanged}[reviewFilter.value];
  const match=reviewMatch&&(!anatomy.value||anatomy.value===item.dataset.anatomy)&&(!center.value||center.value===item.dataset.center)&&tokens.every(token=>value.includes(token));
  item.hidden=!match;
  if(match)visible++;
 }
 document.getElementById('visible').textContent=visible+' / '+cases.length+' cases';
 if(advance||!selected||selected.hidden){
  const index=cases.indexOf(selected);
  const following=cases.slice(index+1).find(item=>!item.hidden);
  if(advance){
   if(following)focusCase(following);
   else if(selected.hidden)selectCase();
   else updateNavigation();
  }else selectCase(following||visibleCases()[0]);
 }else updateNavigation();
}
search.addEventListener('input',filter);
anatomy.addEventListener('change',filter);
center.addEventListener('change',filter);
reviewFilter.addEventListener('change',filter);
for(const item of cases)item.querySelector('.case').addEventListener('click',event=>{
 if(event.ctrlKey||event.metaKey||event.shiftKey||event.altKey)return;
 event.preventDefault();
 selectCase(item);
});
previous.onclick=()=>moveCase(-1);
next.onclick=()=>moveCase(1);
document.addEventListener('keydown',event=>{
 if(event.defaultPrevented||event.isComposing||event.altKey||event.ctrlKey||event.metaKey||event.shiftKey||
    event.target.isContentEditable||event.target.closest?.('input,select,textarea'))return;
 if(event.key==='ArrowUp'||event.key==='ArrowDown'){
  event.preventDefault();
  moveCase(event.key==='ArrowUp'?-1:1);
 }else if(!event.repeat&&(event.key==='1'||event.key==='2')){
  event.preventDefault();
  decideCase(event.key==='1'?'pass':'fail');
 }
});
window.addEventListener('message',event=>{
 if(event.source!==frame.contentWindow||frame.hidden)return;
 const message=event.data;
 if(message?.type==='autoflow-case-step'&&(message.direction===-1||message.direction===1)){
  moveCase(message.direction);
 }else if(message?.type==='autoflow-case-decision'&&message.href===frame.src&&
           (message.decision==='pass'||message.decision==='fail')){
  decideCase(message.decision);
 }
});
selectCase(cases.find(item=>item.querySelector('a.case'))||cases[0]);
filter();'''


def _mapping(value):
    return value if isinstance(value, dict) else {}


def _local_url(value, root):
    if not value:
        return ''
    path = Path(str(value))
    candidates = [path] if path.is_absolute() else [root / path, Path.cwd() / path]
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
            relative = resolved.relative_to(root)
            if resolved.is_file():
                return quote(relative.as_posix(), safe='/')
        except (ValueError, OSError, RuntimeError):
            continue
    return ''


def _local_link(value, root, label):
    url = _local_url(value, root)
    return f'<a href="{escape(url, quote=True)}">{escape(label)}</a>' if url else ''


def _case_details(row, summary):
    qc = _mapping(summary.get('quality_report'))
    status = str(row.get('status') or 'unknown')
    counts = _mapping(qc.get('status_counts'))
    qc_text = ', '.join(f'{counts[key]} {label}' for key, label in
                        [('fail', 'error'), ('warn', 'warning'), ('not_run', 'not evaluated'), ('pass', 'pass')]
                        if key in counts)
    try:
        seconds = float(summary.get('total_time_sec'))
        elapsed = f'{seconds:.2f} s' if math.isfinite(seconds) and seconds >= 0 else 'Not recorded'
    except (TypeError, ValueError, OverflowError):
        elapsed = 'Not recorded'
    lines = [f'Execution {status} · {elapsed}',
             'QC ' + str(qc.get('overall_status') or 'not evaluated') + (f' · {qc_text}' if qc_text else '')]
    lines.extend(str(value) for value in (row.get('error'), summary.get('analysis_report_error')) if value)
    lines.extend(f'{key}: {value}' for key, value in _mapping(summary.get('video_errors')).items())
    return '\n'.join(lines)


def _case_item(row, root):
    summary = _mapping(row.get('summary'))
    file = Path(str(row.get('file') or 'Unknown case'))
    name = str(row.get('case') or summary.get('input_display_name') or file.name)
    parts = (file.stem if row.get('file') else name).split('_')
    has_prefix = len(parts) > 1 and parts[1].lower().startswith('center') and parts[1][6:].isdigit()
    anatomy = str(row.get('anatomy') or summary.get('anatomy') or (parts[0] if has_prefix else ''))
    center = str(row.get('center') or summary.get('center') or (parts[1] if has_prefix else ''))
    status = str(row.get('status') or 'unknown')
    metas = [value for value in (anatomy, center) if value]
    if summary.get('n_planes') is not None:
        metas.append(f"{summary['n_planes']} planes")
    if status != 'ok':
        metas.append(status.capitalize())
    content = f'<span class="name">{escape(name)}</span>'
    if metas:
        content += f'<span class="meta">{escape(" · ".join(metas))}</span>'
    content += '<span class="review-badge" hidden></span><span class="plane-change-badge" hidden>Planes changed</span>'
    path_change = _mapping(row.get('plane_path_change'))
    path_changed = path_change.get('changed') is True
    report = _local_url(summary.get('analysis_report_file'), root)
    if report:
        control = f'<a class="case" href="{escape(report, quote=True)}">{content}</a>'
    else:
        control = f'<button type="button" class="case">{content}</button>'
    details = _case_details(row, summary)
    review_key = sha256(f"{row.get('file') or ''}\n{name}".encode()).hexdigest()
    attrs = {'case': name, 'anatomy': anatomy, 'center': center, 'status': status, 'detail': details,
             'review-key': review_key, 'plane-revision': str(row.get('plane_revision') or ''),
             'plane-path-changed': 'true' if path_changed else 'false'}
    packed = ' '.join(f'data-{key}="{escape(value, quote=True)}"' for key, value in attrs.items())
    links = _local_link(summary.get('quality_report_file'), root, 'QC data')
    if summary.get('output_dir'):
        links += _local_link(Path(str(summary['output_dir'])) / 'summary.json', root, 'Summary data')
    return f'<li {packed}>{control}<span class="case-outputs" hidden>{links}</span></li>', anatomy, center


def render_batch_report_html(results, output_dir, *, review_session=''):
    """Display one case report at a time, with offline relative links."""
    root = Path(output_dir).resolve()
    items = [_case_item(_mapping(row), root) for row in results]
    filters = []
    for index, field, title in ((1, 'anatomy', 'Anatomy'), (2, 'center', 'Center')):
        values = sorted({item[index] for item in items if item[index]})
        options = '<option value="">All</option>' + ''.join(
            f'<option value="{escape(value, quote=True)}">{escape(value)}</option>' for value in values)
        filters.append(f'<label>{title}<select id="{field}">{options}</select></label>')
    rows = ''.join(item[0] for item in items)
    controls = ''.join(filters)
    canonical = _local_link(root / 'batch_report.json', root, 'Batch data')
    icon = penguin_uri()
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f'<title>AutoFlow batch QC</title><link rel="icon" href="{icon}" type="image/png">'
        f'<style>{_STYLE}</style></head><body data-review-session="{escape(review_session, quote=True)}"><main class="layout">'
        '<aside aria-label="Case browser"><div class="sidebar-header">'
        f'<h1><img class="brand-icon" src="{icon}" alt="">Batch QC</h1><div class="filters">'
        '<label class="search">Search<input type="search" id="search" placeholder="Case, anatomy, or center"></label>'
        f'{controls}<label class="review-filter">Review<select id="review-filter"><option value="">All cases</option>'
        '<option value="no-pass">No Pass</option><option value="path-changed">Plane path changed</option>'
        '<option value="either">No Pass or plane path changed</option></select></label>'
        '</div><span id="visible" role="status"></span></div>'
        f'<ul id="cases">{rows}</ul>'
        '<div id="case-review" class="case-review" hidden>'
        '<div class="review-actions" role="group" aria-label="Manual case review">'
        '<button type="button" data-decision="pass" aria-pressed="false" aria-keyshortcuts="1" title="Pass and next (1)">Pass</button>'
        '<button type="button" data-decision="fail" aria-pressed="false" aria-keyshortcuts="2" title="Not passed (2)">Not passed</button></div>'
        '<label id="review-comment-label" hidden>Comment'
        '<textarea id="review-comment" rows="3" placeholder="What needs attention?"></textarea></label>'
        '<p id="review-storage-note" role="status" hidden>Browser storage is unavailable. Changes last until this page is closed.</p>'
        '</div>'
        f'<div class="side-foot">{canonical}</div></aside>'
        '<section class="viewer" aria-label="Case QC report"><div class="viewer-header">'
        '<strong id="selected-case">Select a case</strong><div class="case-nav">'
        '<button type="button" id="previous-case" title="Previous case (↑)" aria-label="Previous case">↑</button>'
        '<button type="button" id="next-case" title="Next case (↓)" aria-label="Next case">↓</button>'
        '<a id="standalone" hidden target="_blank" rel="noopener">Open report ↗</a>'
        '</div></div><iframe id="report" title="Case QC report" hidden></iframe>'
        '<div id="empty"><h2 id="empty-heading">Select a case</h2><p id="case-note"></p><div id="case-links"></div></div>'
        '<noscript><p>Enable JavaScript for filtering and the integrated viewer. Case report links remain visible.</p></noscript>'
        f'</section></main><script>{_SCRIPT}</script></body></html>'
    )


def save_batch_report_html(results, html_path, *, review_session=None):
    '''Atomically replace the overview; the caller owns canonical JSON writes.'''
    target = Path(html_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if review_session is None:
        try:
            with target.open(encoding='utf-8') as previous:
                marker = re.search(r'<body data-review-session="([0-9a-zA-Z._-]*)">', previous.read(16384))
        except FileNotFoundError:
            marker = None
        review_session = marker[1] if marker else ''
    if not re.fullmatch(r'[0-9a-zA-Z._-]*', review_session):
        raise ValueError('Review session must use letters, digits, dots, underscores or hyphens')
    text = render_batch_report_html(results, target.parent, review_session=review_session)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=target.parent,
                                         prefix='.'+target.name+'.', suffix='.tmp', delete=False) as handle:
            temporary = handle.name
            handle.write(text)
        os.replace(temporary, target)
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)
    return str(target)
