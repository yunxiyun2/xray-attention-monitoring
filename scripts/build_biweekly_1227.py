"""Build the December 27 Word report and paired ranking figure from frozen results."""
from pathlib import Path
import re
import json
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

root = Path(__file__).resolve().parents[1]
base = root/'docs/biweekly_report/汇报-邓云溪-12-27'
fig = base.with_name(base.name+'-排序变化.png')
results = root/'results'
loss = results/'eog_1227/loss/training/20261227T051424Z-bfcc47c4'
cal = results/'eog_1227/calibration'
formal = results/'eog_next_round_1221/raw_train_formal/20261222T091254Z-4fa026da'
assert json.loads((loss/'training_status.json').read_text()) == {'status':'complete','smoke_test':False}
assert len(list(loss.glob('*/fold_*/complete.json'))) == 90
assert len(pd.read_csv(loss/'gradients.csv')) == 540
assert json.loads((formal/'result.json').read_text())['n_fits'] == 180
from sklearn.metrics import roc_auc_score
for key, g in pd.read_csv(formal/'window_predictions.csv',keep_default_na=False).groupby(['case','model']):
    print(key,roc_auc_score(g.label,g.probability))

states = pd.read_csv(loss/'state_predictions.csv')
def matrix(model, method):
    group = states[(states.model==model)&(states.calibration==method)]
    x = group.pivot(index='subject',columns='label',values='score').sort_index()
    diff = x[1].to_numpy()[:,None]-x[0].to_numpy()
    return (diff>0)*1.+(diff==0)*.5, list(x.index)

full, ids = matrix('full','rank')
raw = matrix('full','raw')[0]
assert raw.mean()==.72 and full.mean()==.87
for name,n in [('bce_only',4),('without_adv',2),('without_pair',1)]:
    diff = full-matrix(name,'rank')[0]
    assert diff.sum()==n and all(11 in [ids[i],ids[j]] for i,j in zip(*np.nonzero(diff)))
assert len(pd.read_csv(cal/'changed_pairs.csv').query("model=='full' and design=='batch' and method=='rank'"))==19

im=Image.new('RGB',(1800,900),'white')
draw=ImageDraw.Draw(im)
navy='#16354A'
teal='#04786F'
rust='#BF502D'
def label(x,y,t,size=32,c=navy):
    font=ImageFont.truetype('/System/Library/Fonts/STHeiti Medium.ttc',size)
    draw.text((x,y),str(t),font=font,anchor='mm',fill=c)

for x,title,delta in [(176,'校准前后：Rank 对比 Raw',full-raw),
                      (1080,'训练目标：Full 对比仅 BCE',full-matrix('bce_only','rank')[0])]:
    label(x+300,44,title,40)
    label(x+300,115,'清醒被试编号')
    for i,sub in enumerate(ids):
        label(x+i*60+30,175,sub)
        label(x-42,240+i*60,sub)
        for j,v in enumerate(delta[i]):
            a,b=x+j*60,210+i*60
            draw.rectangle((a,b,a+56,b+56),fill={1:teal,-1:rust,0:'#E8EFF3'}[v],
                           outline=navy if i==j else None,width=4)
            if v: label(a+28,b+27,'+' if v>0 else '−',38,'white')
    for i,c in enumerate('困倦被试编号'):
        label(x-111,390+i*46,c)
    label(x+300,860,f'改善 {int((delta>0).sum())} 对     恶化 {int((delta<0).sum())} 对',35)
im.save(fig,dpi=(300,300))

doc=Document()
sec=doc.sections[0]
sec.page_width=Cm(21)
sec.page_height=Cm(29.7)
sec.left_margin=sec.right_margin=Cm(2.25)
sec.top_margin=sec.bottom_margin=Cm(2.1)
sec.header_distance=sec.footer_distance=Cm(1.0)

def run(p,t,size=12,bold=False,color='182E3A'):
    r=p.add_run(t)
    r.bold=bold
    r.font.name='Times New Roman'
    r.font.size=Pt(size)
    r.font.color.rgb=RGBColor.from_string(color)
    r._element.rPr.rFonts.set(qn('w:eastAsia'),'黑体' if bold else '宋体')
    return r

def fmt(p,space=6,spacing=1.5):
    p.paragraph_format.line_spacing=spacing
    p.paragraph_format.space_after=Pt(space)
    p.paragraph_format.space_before=Pt(0)
    return p

run(fmt(sec.header.paragraphs[0]),'邓云溪     /     双周研究进展汇报                                             连续眼电疲劳识别     2026.12',9,True,'406174')
foot=fmt(sec.footer.paragraphs[0])
foot.alignment=2
run(foot,'2026.12.27     /     ',9,False,'406174')
field=OxmlElement('w:fldSimple')
field.set(qn('w:instr'),'PAGE')
foot._p.append(field)

def table(rows):
    rows=[row for row in rows if not re.match(r'^\|[-:| ]+$',row)]
    cells=[[v.strip() for v in row.strip('|').split('|')] for row in rows]
    count=len(cells[0])
    widths={2:[3.9,12.6],3:[3.5,7.2,5.8],4:[5.9,3.3,3.3,4.0],
            5:[4.1,1.8,1.8,1.8,7],6:[3.2,1.6,1.7,1.6,6.2,2.2]}[count]
    if cells[0][0]=='输入条件': widths=[5,1.8,2.6,7.1]
    if cells[0][0]=='观察对象': widths=[7.7,3,3,2.8]
    if cells[0][0]=='对照模板': widths=[3.8,3.7,5.2,3.8]
    t=doc.add_table(rows=0,cols=count)
    t.autofit=False
    for col,w in zip(t.columns,widths): col.width=Cm(w)
    for i,row in enumerate(cells):
        tr=t.add_row()
        tr._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))
        for j,(cell,val) in enumerate(zip(tr.cells,row)):
            cell.width=Cm(widths[j])
            p=fmt(cell.paragraphs[0],3,1.14)
            p.paragraph_format.space_before=Pt(3)
            if j and count>3 and cells[0][0]!='输入条件': p.alignment=1
            run(p,val,10.5 if count<6 else 10,i==0,'0C5360' if not i else '182E3A')
            borders=OxmlElement('w:tcBorders')
            for side,sz in ([('top',12),('bottom',6)] if i==0 else [('bottom',12)] if i==len(cells)-1 else []):
                edge=OxmlElement('w:'+side)
                for k,v in [('val','single'),('sz',str(sz)),('color','30556B')]:
                    edge.set(qn('w:'+k),v)
                borders.append(edge)
            cell._tc.get_or_add_tcPr().append(borders)

lines=base.with_suffix('.md').read_text().splitlines()
tables=[]
for line in lines+['']:
    if line.startswith('|'):
        tables.append(line)
        continue
    if tables:
        table(tables)
        tables=[]
    if not line: continue
    p=fmt(doc.add_paragraph())
    if line.startswith('#'):
        h,title=line.split(' ',1)
        level=len(h)
        if level==2 and not title.startswith('本期'):
            p.paragraph_format.page_break_before=True
        p.paragraph_format.keep_with_next=True
        run(p,title,[0,21,16,12][level],True,'153A53' if level<3 else '086861')
        if level==1: p.alignment=1
    elif line.startswith('!'):
        p.alignment=1
        p.add_run().add_picture(str(fig),width=Cm(15.6))
    elif line.startswith('> '):
        fmt(p,6,1.2)
        run(p,line[2:],9.5,False,'486476')
    else:
        if line.startswith(('汇报人','覆盖周期','研究主题')):
            fmt(p,2,1.3)
        else:
            p.paragraph_format.first_line_indent=Pt(24)
            p.paragraph_format.space_before=Pt(3)
        for i,part in enumerate(line.split('**')):
            if part: run(p,part,12,bool(i%2))
doc.core_properties.author='邓云溪'
doc.core_properties.title='双周研究进展汇报｜连续眼电疲劳识别'
target=base.with_suffix('.docx')
doc.save(target)
check=Document(target)
assert len(check.tables)==9 and len(check.inline_shapes)==1
print(target,len(check.paragraphs),len(check.tables),target.stat().st_size)
