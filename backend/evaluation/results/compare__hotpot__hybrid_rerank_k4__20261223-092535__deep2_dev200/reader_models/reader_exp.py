# ruff: noqa - a one-off experiment script, kept as the record of how the files next to it were made
"""usage: reader_exp.py mode...  modes: direct, read, vote. Evidence = what deep mode v2 found (its own note removed)."""
from exp import *
PRE=os.environ.get('PRE','')
import types,re,html,random,collections
sys.modules.setdefault('openai',types.SimpleNamespace(AsyncOpenAI=lambda **k:None,OpenAI=None))
from answers import is_abstention
from adapters.compare import is_correct
import llm
from adapters.deep_search import READ_SYSTEM,READ_FIELDS,parse_reply,reply_format
D=[json.loads(l) for l in open(glob.glob('backend/evaluation/results/'+os.environ.get('EV','*deep2_dev200'))[0]+'/deep.jsonl',encoding='utf8')]
SYS=llm.PROMPTS['enterprise_q35c' if 'Qwen3' in M else 'enterprise']
def chat(msgs,t,mt,regex=None,n=1):
    b={'model':M,'temperature':t,'max_tokens':mt,'messages':msgs,'n':n}
    if 'Qwen3' in M: b['chat_template_kwargs']={'enable_thinking':False}
    if regex: b['structured_outputs']={'regex':regex}
    o=json.load(urllib.request.urlopen(urllib.request.Request(U+'/chat/completions',json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=280)); return [c['message']['content'] or '' for c in o['choices']]
key=lambda a:' '.join(re.sub(r'\[?\(?(doc|passage)? ?\d+\)?\]?$','',a.lower()).strip(' .').split())
def one(r,mode):
    ctx=[c for c in r['contexts'] if not c.startswith('<kg_fact>Notes')]; q=r['question']; note=''
    if mode!='direct':
        m=[{'role':'system','content':READ_SYSTEM},{'role':'user','content':'Passages:\n'+'\n\n'.join(ctx)+'\n\nQuestion: '+q}]
        outs=[]
        for x in chat(m,0 if mode=='read' else .7,600,reply_format(READ_FIELDS),1 if mode=='read' else 5):
            try: outs.append(parse_reply(x,READ_FIELDS))
            except Exception: pass
        ok=[o for o in outs if o['CHECK']=='YES' and not o['ANSWER'].upper().startswith('MISSING')]
        if ok:
            top,c=collections.Counter(key(o['ANSWER']) for o in ok).most_common(1)[0]
            if mode=='read' or c>=2:
                o=next(o for o in ok if key(o['ANSWER'])==top); note=f"Notes from a first reading (check them against the documents): {o['WHO']} {o['FACT']} So the answer is: {o['ANSWER']}"
    if note: ctx.append('<kg_fact>'+html.escape(note,quote=False)+'</kg_fact>')
    return note[-80:],chat([{'role':'system','content':SYS},{'role':'user','content':f'Context:\n{ctx}\n\nQuestion:\n{q}\n\nAnswer:'}],.1,700)[0]
AL=json.load(open(S+'/aliases.json',encoding='utf8'))
def fair(i,a): return int(not is_abstention(a) and (is_correct(a,D[i]['ground_truth']) or any(is_correct(a,x) for x in AL.get(str(i),[])))) 
if __name__=='__main__':
    for mode in sys.argv[1:]:
        t=time.time(); out=pmap(lambda r:one(r,mode),D,6 if mode!='vote' else 3); tag=M.split('/')[-1][:14]+'_'+mode
        json.dump(out,open(f'{S}/{PRE}rd_{tag}.json','w',encoding='utf8')); print(tag,'fair auto',sum(fair(i,a) for i,(_,a) in enumerate(out)),'string',sum(int(is_correct(a,D[i]['ground_truth']) and not is_abstention(a)) for i,(_,a) in enumerate(out)),'refused',sum(is_abstention(a) for _,a in out),round(time.time()-t),'s',flush=True)
