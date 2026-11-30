"""Descriptive comment analytics; completely separate from target prediction APIs."""
from __future__ import annotations
import hashlib,json,math,re
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import jieba
from .config import PROJECT_ROOT

STOP=set('我们 你们 他们 这个 那个 什么 一个 没有 不是 就是 还是 真的 可以 但是 已经 现在 这样 自己 觉得 知道 时候 为什么 所以 因为 怎么 怎么样 你 我 他 她 它 了 的 吗 呢 啊 吧 也 都 很 和 是 在 就 还 有 不 说 会 对 要 让 被 给 去 来 看 到 从 把 这 那 微博 转发 评论 网页 链接 视频 图片 展开 全文 哈哈 哈哈哈 哈哈哈哈'.split())

def tokens(text):
    return [w for w in jieba.lcut(re.sub(r'https?://\S+|@[^\s：:]+',' ',text),HMM=False)
        if 2<=len(w)<=12 and re.fullmatch(r'[\u4e00-\u9fff]+',w) and w not in STOP]

def redact(text):
    text=re.sub(r'(?<!\d)1[3-9]\d{9}(?!\d)','[号码已脱敏]',text)
    text=re.sub(r'@[\w\-\u4e00-\u9fff]+','[用户已脱敏]',text)
    return text

def analyze(rows,*,allow_unlabelled=False,sentiment_labels=None,sentiment_method=None):
    """Counts use unique nonempty comments; sentiment denominator explicitly labelled."""
    selected=[]; seen=set(); empty=0;duplicates=0
    for row in rows:
        text=str(row.get('text') or '').strip()
        if not text: empty+=1;continue
        key=(text,row.get('date'),row.get('post_id'))
        if key in seen: duplicates+=1;continue
        seen.add(key);selected.append(row)
    if not selected: raise ValueError('no usable real comments')
    counts=Counter();daily=defaultdict(Counter);freq=Counter();docfreq=Counter();texts=[];quotes={}
    invalid_dates=0
    for row in selected:
        try:
            score=float(row['score'])
            label='positive' if score>0 else 'negative' if score<0 else 'neutral'
            if not math.isfinite(score) or abs(score)>100: label='unknown'
        except (KeyError,ValueError,TypeError): label='unknown'
        if sentiment_labels is not None:
            label=sentiment_labels.get(row["id"], "unknown")
        counts[label]+=1
        day=str(row.get('date',''))[:10]
        try:
            from datetime import date
            parsed=date.fromisoformat(day)
            if parsed.year<2020: raise ValueError('timestamp')
            daily[day]['n']+=1;daily[day][label]+=1
        except ValueError: invalid_dates+=1
        ts=tokens(row['text']);freq.update(ts);docfreq.update(set(ts));texts.append(' '.join(ts))
        quotes[row['id']]={'id':row['id'],'text':redact(row['text'])[:260],'sentiment':label,
            'date':day,'source_file':row.get('source_file'),'source_row':row.get('source_row')}
    valid=sum(counts[k] for k in ['positive','neutral','negative'])
    if not valid and not allow_unlabelled: raise ValueError('no valid historical sentiment scores')
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.cluster import KMeans
    clusters=[];k=0
    try:
        vectorizer=TfidfVectorizer(tokenizer=str.split,token_pattern=None,max_features=5000,min_df=3 if len(texts)>=100 else 1,max_df=.95)
        matrix=vectorizer.fit_transform(texts)
        k=min(6,matrix.shape[0],matrix.shape[1])
        model=KMeans(n_clusters=k,random_state=42,n_init=10,max_iter=200)
        labels=model.fit_predict(matrix);vocab=vectorizer.get_feature_names_out();clusters=[]
        for i in range(k):
            ids=np.flatnonzero(labels==i)
            center=model.cluster_centers_[i]
            keywords=[str(vocab[j]) for j in np.argsort(center)[-8:][::-1] if center[j]>0]
            # Representative excerpts selected by centroid similarity, not model-generated.
            similarities=np.asarray(matrix[ids].dot(center)).ravel()
            reps=[quotes[selected[int(ids[j])]['id']] for j in np.argsort(similarities)[-3:][::-1]]
            clusters.append({'id':f'cluster_{i}','keywords':keywords,'n':int(len(ids)),
                'share':len(ids)/len(selected),'representatives':reps,
                'kind':'lexical_topic_cluster_not_stance_or_causal_label'})
    except ValueError as exc:
        if not any(word in str(exc) for word in ('empty vocabulary','no terms remain','max_df corresponds')):raise
        clusters=[];k=0
    peak=max(daily,key=lambda d:daily[d]['n']) if daily else None
    evidence=[{'id':'sample_scope','text':f'原始选中 {len(rows)} 条；去重后有效文本 {len(selected)} 条；有有效历史情感分数 {valid} 条。'},
        {'id':'sentiment_distribution','text':json.dumps({k:{'n':counts[k],'share':counts[k]/valid if valid else None} for k in ['positive','neutral','negative']},ensure_ascii=False)},
        {'id':'temporal_peak','text':json.dumps({'date':peak,**dict(daily[peak])} if peak else {},ensure_ascii=False)}]
    for c in clusters:
        evidence.append({'id':c['id'],'text':json.dumps(c,ensure_ascii=False)})
    for q in quotes.values():
        if any(q['id']==r['id'] for c in clusters for r in c['representatives']):
            evidence.append({'id':q['id'],'text':q['text']})
    return {'topic':selected[0]['topic'],'raw_rows':len(rows),'n_comments':len(selected),'n_duplicates':duplicates,
        'n_empty':empty,'n_sentiment_valid':valid,'n_sentiment_unknown':counts['unknown'],'n_invalid_dates':invalid_dates,
        'sentiment':{k:{'n':counts[k],'share':counts[k]/valid if valid else None} for k in ['positive','neutral','negative']},
        'sentiment_method':sentiment_method or ('历史情感分数：>0积极，=0中性，<0消极；缺失/非有限/绝对值>100不进入情绪分母；非新模型预测' if valid else '本批评论尚未完成情感标注，不计算积极、中性、消极占比'),
        'daily':[{'date':d,**dict(v)} for d,v in sorted(daily.items())],
        'peak':{'date':peak,**dict(daily[peak])} if peak else {},
        'word_frequencies':[{'word':w,'count':n,'document_count':docfreq[w]} for w,n in freq.most_common(100)],
        'clusters':clusters,'evidence':evidence,'method':{'cluster':'TF-IDF + KMeans','n_clusters':k,'seed':42},
        'scope':'历史采集样本，不代表全网；词汇主题簇不直接等于支持/反对立场'}

def load_rows(topic):
    manifest=PROJECT_ROOT/'runs/report_v3/comments_fast/manifest.json'
    m=json.loads(manifest.read_text(encoding='utf-8'))
    if topic not in m['topics']: raise ValueError('no prepared raw comments for this event')
    path=Path(m['topics'][topic]['path'])
    if not path.is_absolute(): path=manifest.parent/path
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]

def save_analysis(topic,out):
    return save_analysis_value(analyze(load_rows(topic)),out)

def save_analysis_value(value,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    (out/'analysis.json').write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    from wordcloud import WordCloud
    font=Path('C:/Windows/Fonts/msyh.ttc')
    if not font.exists(): font=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    if not font.exists(): raise FileNotFoundError('Chinese font required for word cloud')
    if not value['word_frequencies']:
        from PIL import Image,ImageDraw,ImageFont
        image=Image.new('RGB',(1200,500),'white');ImageDraw.Draw(image).text((60,200),'暂无可统计词项',fill='#687c8c',font=ImageFont.truetype(str(font),36))
        image.save(out/'wordcloud.png')
    else:
        image=WordCloud(font_path=str(font),width=1200,height=500,background_color='white',
            random_state=42,colormap='viridis',max_words=70).generate_from_frequencies({x['word']:x['count'] for x in value['word_frequencies']})
        image.to_file(str(out/'wordcloud.png'))
    import csv
    with (out/'word_frequencies.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['word','count','document_count']);w.writeheader();w.writerows(value['word_frequencies'])
    return value
