"""Local-only Streamlit lab dashboard. Run from repo root."""
import json,sys,subprocess,uuid,platform
from pathlib import Path
import pandas as pd
import streamlit as st
from gesturex.benchmarks import summarize,image_benchmark,matmul_benchmark
from gesturex.artifacts import inspect_task

ROOT=Path(__file__).resolve().parent
RUNS=ROOT/'runs'
TASK=ROOT/'gesture_recognizer.task'
RUNS.mkdir(exist_ok=True)
st.set_page_config(page_title='GestureX | DLAC Lab',page_icon='✋',layout='wide')
st.markdown("""<style>
[data-testid="stAppViewContainer"] {background: #101722;}
[data-testid="stSidebar"] {background: #172231;}
[data-testid="stMetric"] {background: #192738;padding: 12px;border-radius: 10px;}
</style>""",unsafe_allow_html=True)
st.sidebar.title('GestureX')
st.sidebar.caption('DLAC / 30 · V2 / v0.5 target')
page=st.sidebar.radio('Workspace',['Overview','GestureX v0.1–v0.5','Live detection','CPU benchmark','CPU vs GPU','Model artefacts','W2 Data seal','W3 Autograd','W4 Optimizers','Test reports','Version history'])
st.title('GestureX / '+page)
st.caption('Cross-user & cluttered-background gesture recognition | Practical v0.1–v0.5 · SLM W1–W4')
def command(args,timeout=180):
    try:
        p=subprocess.run([sys.executable,*args],cwd=ROOT,capture_output=True,text=True,timeout=timeout)
        if p.returncode: st.error(f'Process exited with code {p.returncode}')
        else: st.success('Process completed successfully')
        st.code((p.stdout+'\n'+p.stderr).strip() or '(no output)')
        return p.returncode==0
    except (OSError,subprocess.TimeoutExpired) as e: st.error(str(e));return False
def launch(args):
    existing=st.session_state.get('camera_process')
    if existing is not None and existing.poll() is None:
        st.warning('Close the existing camera window before launching another.')
        return
    try:
        log=RUNS/'studio.log'
        with log.open('w',encoding='utf8') as f:
            proc=subprocess.Popen([sys.executable,*args],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
        st.session_state.camera_process=proc
        st.success('Local camera process launched. Check its desktop window and live log.')
    except OSError as e: st.error(str(e))
def download_csv(df,name):
    st.download_button('Download '+name,df.to_csv(index=False).encode(),name,'text/csv')
if page=='Overview':
    c=st.columns(4)
    for col,label,value in zip(c,['Project','Variant','Scope','SLO target'],['30','V2','v0.5 target','<100 ms']): col.metric(label,value)
    st.info('Course gates remain pending until real evidence is collected. No physical p95 or subject-independent accuracy claim yet.')
    st.markdown('**Workflow:** live baseline → sealed subjects → CUDA primitives → dgrad gradient checks → optimizer grid.')
    st.write('Pretrained model available:',TASK.is_file())
    st.write('Python:',platform.python_version())
    st.write('Platform:',platform.platform())
elif page=='VisionPort v0.1–v0.5':
    st.info('Same pretrained YOLO detector across CPU, CUDA, FP16 and INT8. Separate from MediaPipe skeleton and individual SLM weeks.')
    st.markdown('Setup: install requirements-vision.txt; obtain official HaGRIDv2 YOLOv10n gesture weights. See docs/VISIONPORT.md.')
    weights=ROOT/'models'/'YOLOv10n_gestures.pt'
    st.write('Original checkpoint present:',weights.is_file())
    st.code('python -m gesturex.vision live --device cpu')
    st.code('python -m gesturex.vision bench --image data/sample.jpg --device cpu --out runs/vision-cpu\npython -m gesturex.vision bench --image data/sample.jpg --device 0 --out runs/vision-gpu')
    st.code('python -m gesturex.vision export --mode fp16\npython -m gesturex.vision export --mode int8 --data data/vision-seal/dataset.yaml')
    st.caption('INT8 requires representative subject-disjoint training calibration data. Build engines locally; no speedup assumed.')
    c=st.columns(3)
    idx=c[0].number_input('Camera index',0,12,0)
    backend=c[1].selectbox('Camera backend',['dshow','msmf','auto'] if sys.platform=='win32' else ['auto'])
    device=c[2].selectbox('Inference device',['cpu','0'])
    if st.button('Launch YOLO live',disabled=not weights.is_file()):
        launch(['-m','gesturex.vision','live','--device',device,'--camera',str(idx),'--backend',backend])
    st.caption('Press Q in native window to close.')
    results=[]
    for label in ('cpu','gpu','fp16','int8'):
        path=RUNS/f'vision-{label}'/'summary.json'
        if path.exists(): results.append(dict(mode=label,**json.loads(path.read_text())))
    if results:
        df=pd.DataFrame(results);st.dataframe(df.drop(columns=['detections'],errors='ignore'))
        st.caption('Compare only rows with matching source image, input size and benchmark protocol. Torch memory excludes non-PyTorch allocations.')
    else: st.warning('No detector benchmark evidence yet.')
    evals=[]
    for label in ('fp32','fp16','int8'):
        path=RUNS/f'eval-{label}.json'
        if path.exists(): evals.append(dict(mode=label,**json.loads(path.read_text())))
    if evals:
        st.dataframe(pd.DataFrame(evals))
        if len({r['data_seal_sha256'] for r in evals})==1 and any(r['mode']=='fp32' for r in evals):
            base=next(r['map50_95'] for r in evals if r['mode']=='fp32')
            st.dataframe(pd.DataFrame([{'mode':r['mode'],'mAP50-95 drop (pp)':100*(base-r['map50_95'])} for r in evals]))
    else: st.warning('Held-out accuracy pending.')
elif page=='Live detection':
    st.write('The camera runs in a native desktop window to avoid browser buffering. Q/Esc closes the visual demo.')
    c=st.columns(3)
    idx=c[0].number_input('Camera index',0,12,0)
    backend=c[1].selectbox('Backend',['dshow','msmf','auto'] if sys.platform=='win32' else ['auto'])
    hands=c[2].selectbox('Hands',[1,2])
    if st.button('Check camera source'): launch(['-m','gesturex.camera_preview','--camera',str(idx),'--backend',backend])
    if st.button('Start live gesture studio',type='primary',disabled=not TASK.is_file()):
        launch(['-m','gesturex.demo','--camera',str(idx),'--backend',backend,'--hands',str(hands)])
    if not TASK.is_file(): st.warning('Download the official gesture_recognizer.task to the repository root first.')
    if st.button('Stop camera process'):
        proc=st.session_state.get('camera_process')
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try: proc.wait(timeout=5)
            except subprocess.TimeoutExpired: proc.kill(); proc.wait()
        st.info('Camera process stopped. For measurement CSVs, quit the baseline window with Q instead.')
    proc=st.session_state.get('camera_process')
    if proc is not None: st.write('Process status:', 'running' if proc.poll() is None else f'exited ({proc.returncode})')
    if (RUNS/'studio.log').exists(): st.code((RUNS/'studio.log').read_text(errors='replace')[-3500:])
    st.caption('Use the original W1 camera module to capture timing CSVs, and external reference video for physical onset latency.')
elif page=='CPU benchmark':
    st.write('VisionPort-style repeated inference: one uploaded hand image, 10 warmups, 3 runs × 200 predictions by default. Decode and camera are excluded.')
    image=st.file_uploader('Local gesture image',type=['png','jpg','jpeg'])
    if image: st.image(image,width=280)
    iterations=st.number_input('Predictions per run',10,200,200,step=10)
    if st.button('Run CPU image benchmark',disabled=not (image and TASK.exists())):
        try:
            with st.spinner('Measuring CPU inference'):
                rows,labels=image_benchmark(image.getvalue(),TASK,iterations=int(iterations))
            df=pd.DataFrame(rows); result=summarize(df.ms)
            dest=RUNS/f'cpu-image-{uuid.uuid4().hex[:8]}.csv'; df.to_csv(dest,index=False)
            st.session_state.cpu_result=(df,result,labels,dest.name)
        except Exception as e: st.error(str(e))
    if 'cpu_result' in st.session_state:
        df,result,labels,name=st.session_state.cpu_result
        c=st.columns(3);c[0].metric('Mean',f"{result['mean_ms']:.2f} ms");c[1].metric('p95',f"{result['p95_ms']:.2f} ms");c[2].metric('Predictions/s',f"{result['throughput_per_s']:.1f}")
        st.write(labels); st.line_chart(df['ms']); download_csv(df,name)
    st.caption('Not camera-loop or gesture-onset latency; not accuracy.')
elif page=='CPU vs GPU':
    import torch
    st.write('PyTorch:',torch.__version__,'CUDA build:',torch.version.cuda,'CUDA available:',torch.cuda.is_available())
    if torch.cuda.is_available(): st.write('GPU:',torch.cuda.get_device_name(0),'VRAM GiB:',round(torch.cuda.get_device_properties(0).total_memory/2**30,2))
    else: st.warning('CUDA unavailable in this interpreter. Only CPU benchmark will run.')
    st.info('W2 matrix multiplication comparison on the same FP32 workload. This is not a GPU MediaPipe inference benchmark.')
    size=st.selectbox('Square matrix size',[128,256,512,1024],index=2)
    if st.button('Run synchronized matrix benchmark'):
        try:
            with st.spinner('Measuring matrix operations'):
                result,rows=matmul_benchmark(size)
            df=pd.DataFrame(rows); dest=RUNS/f'matmul-{uuid.uuid4().hex[:8]}.csv';df.to_csv(dest,index=False)
            st.session_state.matrix_result=(result,df,dest.name,size)
        except Exception as e: st.error(str(e))
    if 'matrix_result' in st.session_state:
        result,df,name,measured_size=st.session_state.matrix_result
        st.write('Measured size:',measured_size);st.dataframe(pd.DataFrame(result).T)
        if 'cuda' in result: st.metric('Matrix mean speedup',f"{result['cpu']['mean_ms']/result['cuda']['mean_ms']:.2f}x")
        download_csv(df,name)
elif page=='Model artefacts':
    if TASK.exists():
        info=inspect_task(TASK);st.json(info)
    else: st.warning('Local model file missing.')
    st.write('MediaPipe task → bundled model assets → CPU inference. A task bundle is not a PyTorch checkpoint or a TensorRT engine.')
    st.caption('ONNX, FP16 and INT8 export are available in the v0.1–v0.5 practical workflow; actual engine builds are pending.')
elif page=='W2 Data seal':
    st.write('Use consented recordings and globally unique subject IDs; raw videos stay local.')
    st.code('python -m gesturex.seal data/manifest.csv data/raw data/splits.json')
    seal=ROOT/'data'/'splits.json'
    if seal.exists():
        obj=json.loads(seal.read_text()); groups={k:set(v) for k,v in obj['subjects'].items()}
        overlap=any(a&b for i,a in enumerate(groups.values()) for b in list(groups.values())[i+1:])
        st.write('Subjects per split:',{k:len(v) for k,v in groups.items()})
        st.metric('Selected raw GB',f"{obj['total_bytes']/1e9:.4f}")
        st.write('Subject IDs disjoint:',not overlap)
        st.caption('Manifest summary only; identity/near-duplicate audit and full disk cap must also be verified.')
    else: st.warning('Real dataset seal not present.')
elif page=='W3 Autograd':
    st.write('Custom reverse-mode engine, stable cross entropy, finite-difference checks and PyTorch parity.')
    if st.button('Run 11 gradient checks'): command(['-m','pytest','-q','tests/test_grad.py'])
    if st.button('Run 100-step PyTorch parity'): command(['-m','gesturex.parity'])
elif page=='W4 Optimizers':
    st.write('SGD, Momentum, Adam and AdamW; 3 learning rates × 2 schedules × 3 seeds.')
    if st.button('Run 72 synthetic smoke experiments'):
        command(['-m','gesturex.grid','--smoke','--epochs','2','--out','runs/ui-smoke'])
    for path in [RUNS/'ui-smoke'/'summary.json',RUNS/'w4'/'summary.json']:
        if path.exists():
            obj=json.loads(path.read_text()); st.write(str(path.relative_to(ROOT)))
            st.warning('Synthetic smoke only' if obj.get('synthetic_smoke') else 'Real-data validation results; test accuracy not established')
            st.dataframe(pd.DataFrame(obj.get('seed_bands',[])))
    st.code('python -m gesturex.features data/splits.json data/raw data/features.npz\npython -m gesturex.grid --features data/features.npz --out runs/w4')
elif page=='Test reports':
    if st.button('Run CPU unit tests'): command(['-m','pytest','-q'])
    paths=sorted(p for p in RUNS.rglob('*.csv') if p.is_file())
    if paths:
        path=st.selectbox('Local measurement file',paths,format_func=lambda p:str(p.relative_to(ROOT)))
        try:
            df=pd.read_csv(path);st.dataframe(df.head(200));download_csv(df,path.name)
            if {'loop_ms','inference_ms'}<=set(df.columns) and len(df):
                st.json({'host_loop':summarize(df.loop_ms),'inference':summarize(df.inference_ms)})
                st.caption('Host loop is not physical onset-to-action latency.')
        except Exception as e: st.error(str(e))
    else: st.info('No local measurements yet.')
elif page=='Version history':
    st.subheader('Class practical roadmap')
    st.table(pd.DataFrame([['v0.1','Basic gesture detection','MediaPipe live baseline observed; YOLO checkpoint pending'],['v0.2','Baseline measurement','YOLO CPU benchmark and held-out metrics pending'],['v0.3','GPU inference','CUDA PyTorch and actual YOLO GPU comparison pending'],['v0.4','FP16 / TensorRT','Export code present; engine build and benchmark pending'],['v0.5','INT8 / PTQ','Export code present; representative calibration and evaluation pending']],columns=['Version','Milestone','Evidence status']))
    st.caption('No v0.6–v0.12 implementation. These are development targets, not verified releases.')
    st.subheader('Individual SLM requirements (separate track)')
    st.table(pd.DataFrame([['W1','Pretrained webcam baseline; physical measurement pending'],['W2','Subject seal & CUDA primitives; real data/GPU pending'],['W3','Autograd and parity; GPU proof pending'],['W4','Optimizer grid; real training pending']],columns=['Week','Scope']))
