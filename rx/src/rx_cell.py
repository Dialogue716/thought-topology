# RX34 | fresh-seed repeat of the three conditions for task B (B0 no first answer, BL its last line, BF all of it)
# one NVIDIA A100 (output cap 4,096) only | earlier records are only read, none is repeated
import builtins, uuid
import sys, os, time, base64, io, tempfile, hashlib, subprocess, zipfile, json, signal, threading, datetime, collections
from pathlib import Path

RX_WORK = {'A100': 10 * 3600}                        # no new block is started after this many seconds
RX_EXTRA = 65 * 60                                                   # read-outs, sealing and export; then the runtime is released



def rx_now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds')


def rx_prepare():
    """Check and unpack the two embedded packages into one fresh folder: the AC31 run package and the RX34 files."""
    blobs = [base64.b64decode(PAYLOAD_AC31, validate=True), base64.b64decode(PAYLOAD_RX34, validate=True)]
    if [hashlib.sha256(b).hexdigest() for b in blobs] != [BINDING_AC31, BINDING_RX34]:
        raise ValueError('Wrong package. Download the file again.')
    src = Path(tempfile.mkdtemp(prefix='rx34src-'))
    for blob in blobs:
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            if any(Path(k).is_absolute() or '..' in Path(k).parts for k in z.namelist()):
                raise ValueError('archive')
            z.extractall(src)
    text = (src / 'scripts' / 'setup_gpu.sh').read_text()             # same steps; the GPU check also accepts an A100
    if text.count('scripts/preflight.py') != 6:
        raise ValueError('setup script differs from the one this cell was written for')
    (src / 'scripts' / 'rx_setup_gpu.sh').write_text(text.replace('scripts/preflight.py', 'rx_pf.py'))
    return src


def rx_step(label, command, env, cwd, limit, logdir):
    """Run one command. Show its RXLIVE lines and a heartbeat. On failure show the last lines of its log."""
    if limit <= 0:
        raise TimeoutError('no time left for ' + label)
    print('RX34', label, 'started', rx_now(), flush=True)
    tail = collections.deque(maxlen=40)
    start = time.monotonic()
    with (Path(logdir) / (label + '.log')).open('w') as log:
        child = subprocess.Popen(command, env=env, cwd=cwd, start_new_session=True, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True, errors='replace')

        last_progress = start
        last_file = 'none'
        def reader():
            nonlocal last_progress, last_file
            for line in child.stdout:
                if line.startswith(('RXCOMMIT ', 'RXLIVE ')):
                    last_progress = time.monotonic()
                if line.startswith('RXCOMMIT '):
                    last_file = line.split()[-1][:32]
                log.write(line)
                tail.append(line.rstrip()[:300])
                if line.startswith(('RXLIVE ', 'RXIO ')):
                    print(line.rstrip()[:300], flush=True)

        thread = threading.Thread(target=reader, daemon=True)
        thread.start()
        try:
            while child.poll() is None:
                waited = time.monotonic() - start
                if label.startswith('worker') and time.monotonic()-last_progress > 1800:
                    raise TimeoutError('worker made no confirmed progress for 30 minutes')
                if waited > limit:
                    raise TimeoutError(label + ' exceeded its time limit')
                if int(waited) % 120 == 119 and label != 'worker':
                    info = ('| last receipt %s | progress age %.0fs' %
                            (last_file, time.monotonic()-last_progress)) if label.startswith('worker') else ''
                    print('RX34', label, 'running %d s' % waited, info, flush=True)
                time.sleep(1)
            thread.join(timeout=10)
        finally:
            if child.poll() != 0:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                child.wait(timeout=10)
            child.stdout.close()
    if child.returncode:
        print('\n'.join(x for x in tail if 'https://' not in x), flush=True)
        raise ChildProcessError('RX34 %s failed. Check the last confirmed receipt.' % label)
    print('RX34', label, 'done %.0f s' % (time.monotonic() - start), flush=True)


TZ_RX = datetime.timezone(datetime.timedelta(hours=8))
PREFIX_RX = 'COMP4901B_RX34R32'
RX_LIMIT = 1797729805.2541502  # original run's absolute deadline, 09:23:25 SGT
RX_PREVIOUS = '9136642800944dea930854a8f0574e2c'
RX_HOLD_SHA = 'c6654cb57d31d577defd0c4f9754b11a56cd7cca297b6e4870071b32b94d627f'


def approve_replacement(root, kind, store, c):
    c.need(kind == 'A100', 'replacement requires an A100')
    old = root/('COMP4901B_RX34_HOLD_'+RX_PREVIOUS+'.json')
    blob = store.read(old)
    c.need(c.sha(blob) == RX_HOLD_SHA, 'original HOLD differs')
    prior = json.loads(blob)
    c.need(prior['incident'] is True and prior['complete'] is False and
           prior['run_id'] == RX_PREVIOUS and prior['pending'] == [] and
           sum(k.startswith('R_o') for k in prior['local_base64']) == 255,
           'incorrect HOLD')
    print('RX34 v3.2 | A100 | prior HOLD 255 excluded | full replacement 720 | original deadline',flush=True)



def limits(kind, go):
    if kind != 'A100' or go >= RX_LIMIT:
        raise ValueError('HOLD | 已到 2026-12-20 09:23:25 SGT 或机型不是 A100。')
    end = min(go + RX_WORK[kind], RX_LIMIT)
    return end, end + RX_EXTRA


def stamp(epoch):
    return datetime.datetime.fromtimestamp(epoch, TZ_RX).isoformat(timespec='seconds')


class Lease:
    """A single generation of timers in a fresh runtime. No timer from a failed rerun can fire later."""
    def __init__(self, runtime):
        self.runtime = runtime
        self.lock = threading.Lock()
        self.timer = None
        self.epoch = 0
        self.releasing = False
        self.closed = False

    def arm(self, until):
        with self.lock:
            if self.releasing or self.closed or until <= time.time():
                raise TimeoutError('RX34 lease expired')
            self.epoch += 1
            if self.timer:
                self.timer.cancel()
            self.timer = threading.Timer(max(.1,until-time.time()),self.release,args=(self.epoch,))
            self.timer.daemon = True
            self.timer.start()

    def release(self, epoch=None):
        with self.lock:
            if (epoch is not None and self.epoch != epoch) or self.releasing or self.closed:
                return
            self.releasing = True
            if self.timer:
                self.timer.cancel()
            self.epoch += 1
        print('RX34 RELEASE | 正在请求释放运行时',rx_now(),flush=True)
        for pause in (0,3,10):
            try:
                if pause:
                    time.sleep(pause)
                self.runtime.unassign()
                self.closed = True
                return
            except Exception as exc:
                print('释放请求未获确认',type(exc).__name__,flush=True)
        print('HOLD | 请在 Colab 核实运行时已断开并删除。',flush=True)


def clean_start(drive, w, store):
    if store.present(w) or store.present(drive/PREFIX_RX):
        raise ValueError('HOLD | 已有 RX34 工作目录，禁止覆盖或跨运行时拼接。')
    if any(p.name.startswith(PREFIX_RX+'_') and p.suffix == '.json'
           for p in store.retry(lambda:list(drive.iterdir()))):
        raise ValueError('HOLD | MyDrive 已有 RX34 导出，请保留原记录。')


def reserve(w,d,config,store,c):
    w.mkdir()
    local = w/'study'
    local.mkdir()
    d.mkdir(exist_ok=False)
    with (d/'ACTIVE').open('xb') as out:
        out.write(config['session_id'].encode())
        out.flush()
        os.fsync(out.fileno())
    c.need(store.read(d/'ACTIVE') == config['session_id'].encode() and not store.entries(d), 'reservation failed')
    public = {k:v for k,v in config.items() if k not in ('session_id','supervisor')}
    store.save(w/'session.json',c.raw(config))
    store.Ledger(local,d,config).put('run.json',public)


def assert_owner(w,d,cfg,store,c):
    c.need(store.read(d/'ACTIVE') == cfg['session_id'].encode(), 'lost writer lock')
    c.need(store.read(w/'session.json') == c.raw(cfg), 'session changed')
    public = {k:v for k,v in cfg.items() if k not in ('session_id','supervisor')}
    c.need(store.read(w/'study'/'run.json') == store.read(d/'run.json') == c.raw(public), 'run changed')


def run_worker(src,w,d,cfg,env,worker,store,c,step=rx_step):
    """At most one child restart, same process owner and deadline, after a closed block or a closed probe."""
    local = w/'study'
    events = c.read_plan(src/'rx_plan.json')['events']
    for attempt in (1,2):
        store.check_idle(w)
        assert_owner(w,d,cfg,store,c)
        before = store.entries(local)
        try:
            step('worker%d'%attempt, [str(w/'venv/bin/python'),'-B','-u','rx_worker.py'],env,src,
                 cfg['hard_stop']-12*60-time.time(),w)
            c.need(store.present(w/'worker_done.json'), 'missing worker acknowledgement')
            return
        except ChildProcessError:
            store.check_idle(w)
            if store.present(w/'worker_done.json'):
                print('RX34 | worker 整理阶段退出，将独立核对全部已保存记录。',flush=True)
                return
            if attempt==2 or time.time() >= cfg['deadline'] or store.present(d/'STOP'):
                raise
            records = store.reconcile(local,d,cfg)
            count,nf = worker.record_count(records,events,cfg)
            if not (count and (count == len(events) or events[count]['pos']==0) and
                    any(k.startswith(('R_o','F_n')) and k not in before for k in records)):
                raise
            print('RX34 | 同一运行时安全边界，已核对双份记录，仅续未发请求。',flush=True)


def export(src,w,d,cfg,worker,store,c):
    """Reconstruct from verified pairs. Never read an old review as the current result."""
    assert_owner(w,d,cfg,store,c)
    local = w/'study'
    records = store.reconcile(local,d,cfg)
    c.need(not {'review.json','complete.json'}.intersection(records), 'stale seal')
    c.need(not store.pending(records), 'unresolved request')
    events = c.read_plan(src/'rx_plan.json')['events']
    loads = [v for k,v in records.items() if k.startswith('load_')]
    c.need(loads and all(item['env_sha256']==c.dig(item['env'])==records['pre.json']['env_sha256']
           and item['session']==dict(cfg,env_sha256=item['env_sha256']) for item in loads), 'load records')
    c.need(all(row['session_id']==cfg['session_id'] for k,row in records.items() if k.startswith(('R_','F_'))),
           'mixed session')
    done = json.loads(store.read(w/'worker_done.json'))
    review = worker.make_review(records,events,cfg,done['stopped'],done['forced_note'])
    c.need(review['rows'] and c.dig(review)==done['review_sha256'] and cfg['run_id']==done['run_id'], 'worker digest or empty run')
    complete = review['sampling_complete'] and review['force_complete'] and not review['stopped']
    c.need(complete is done['complete'], 'completion drift')
    stem = PREFIX_RX if complete else PREFIX_RX+'_partial_'+cfg['run_id']
    receipts, summary = [d.parent/(stem+'_'+label+'.json') for label in ('receipts','summary')]
    c.need(not store.present(receipts) and not store.present(summary), 'old export')
    records['review.json'] = review
    inv = {k:c.dig(v) for k,v in records.items()}
    seal = dict(format=c.FORMAT,run_id=cfg['run_id'],complete=complete,inventory=inv,root=c.dig(inv),
                training=False,solver_update=False,sgt=rx_now(),scope=c.TAG)
    records['complete.json'] = seal
    envelope = dict(session=cfg,review=review,complete=complete,review_sha256=c.dig(review),
                    receipt_root=seal['root'],run_id=cfg['run_id'])
    led = store.Ledger(local,d,cfg)
    led.put('review.json',review)
    led.put('complete.json',seal)
    store.publish(w,d,cfg,receipts,c.raw(records))
    store.publish(w,d,cfg,summary,c.raw(envelope))
    c.need(store.read(receipts)==c.raw(records) and store.read(summary)==c.raw(envelope), 'export readback')
    print('RX34', 'COMPLETE' if complete else 'PARTIAL', '| R',len(review['rows']),'/ 720 | F complete',
          review['force_complete'],'|',receipts.name,summary.name,'|',seal['root'],flush=True)
    return receipts, summary


def incident(w,d,cfg,store,c,exc):
    """Keep a non-analytical local snapshot distinct from all result names."""
    print('RX34 HOLD | 未确认完成。保留原目录，禁止重新启动。',type(exc).__name__,flush=True)
    if not store.present(w/'session.json') or store.read(w/'session.json')!=c.raw(cfg):
        return
    local = w/'study'
    # Save the local evidence before any more Drive reads. Never repair a
    # possibly in-flight path on a terminal failure. Only a distinct HOLD is attempted.
    try:
        pending_io = json.loads(store.read(w/store.FENCE)) if store.present(w/store.FENCE) else None
    except (ValueError,OSError):
        pending_io = {'unreadable':True}
    snapshot = {k:base64.b64encode((local/k).read_bytes()).decode('ascii') for k in store.entries(local)}
    marker = dict(incident=True, complete=False, error=type(exc).__name__, run_id=cfg['run_id'],
                  pending=store.pending(snapshot), pending_io=pending_io, local_base64=snapshot)
    target = PREFIX_RX+'_HOLD_'+cfg['run_id']+'.json'
    store.save(w/target,c.raw(marker))
    if os.path.ismount('/content/drive'):
        rescue = w/'incident'
        rescue.mkdir()
        store.publish(rescue,d,cfg,d.parent/target,c.raw(marker))
        print('RX34 | 故障快照',target,'未决记录',marker['pending'],flush=True)


def environment(src,work,drive,base):
    env = dict(os.environ)
    for key in list(env):
        if key.startswith(('TT_', 'VLLM_', 'RX_', 'HF_', 'HUGGING_FACE_')) or key in (
                'PYTHONPATH','PYTHONHOME','PIP_PREFIX','PIP_TARGET','PIP_USER','PIP_PYTHON','TRANSFORMERS_OFFLINE'):
            env.pop(key,None)
    env.update(TT_WORKSPACE=str(work), TT_BASE_PYTHON=base, TT_FROZEN_CONSTRAINTS=str(src/'pins.txt'),
               PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',PYTHONUNBUFFERED='1',
               HF_HUB_DISABLE_IMPLICIT_TOKEN='1',HF_HUB_DISABLE_TELEMETRY='1',VLLM_NO_USAGE_STATS='1',
               RX_W=str(work),RX_DRIVE=str(drive))
    return env


def setup_phase(phase,env,src,w,end,ready,step=rx_step):
    # No model requests here. Only retry a transient transport failure within the original phase window.
    until = min(end,time.time()+1800)
    for attempt in (1,2):
        ready()
        label = phase + str(attempt)
        try:
            step(label,['bash','scripts/rx_setup_gpu.sh','--'+phase],env,src,until-time.time(),w)
            return
        except ChildProcessError:
            log = (w/(label+'.log')).read_text(errors='replace')[-16000:].lower()
            if attempt==2 or time.time()+60>=until or not any(x in log for x in
                    ('connection reset','readtimeout','timed out','temporarily unavailable','temporary failure',
                     'connection aborted','502 bad gateway','503 service unavailable','504 gateway timeout')):
                raise
            print('RX34 | 临时网络故障，同一准备阶段限时再试一次。',flush=True)
            time.sleep(10)


def run_rx34():
    from google.colab import drive, runtime
    if getattr(builtins,'_RX34_lease',None) is not None:
        raise RuntimeError('HOLD | 同一内核不得再次启动 RX34。')
    lease = Lease(runtime)
    builtins._RX34_lease = lease
    mount = Path('/content/drive')
    root = mount/'MyDrive'
    w = Path('/content/tt34_rx')
    d = root/PREFIX_RX
    cfg = None
    mounted = False
    try:
        lease.arm(min(time.time()+45*60,RX_LIMIT))
        src = rx_prepare()
        # Avoid a previously imported project module, including a stale scripts package.
        package_names = {p.stem for p in src.glob('*.py')} | {'scripts'}
        for key in list(sys.modules):
            if key.split('.')[0] in package_names:
                del sys.modules[key]
        sys.path.insert(0,str(src))
        for key in ('RX_W','RX_DRIVE','TT_BASE_PYTHON'):
            os.environ.pop(key,None)
        import rx_core as c, rx_store as store, rx_worker as worker, rx_pf
        from scripts import hostcheck
        c.need(worker.W==w and worker.D==d, 'workspace mismatch')
        plan = c.read_plan(src/'rx_plan.json')
        c.need(plan['parents']==dict(ac25r=c.PARENT25,ac26=c.PARENT26,ac27r=c.PARENT27,ac31=c.PARENT31),
               'parent bindings')
        name,kind = rx_pf.probe_gpu()
        limits(kind,time.time())
        base,version = rx_pf.pick_python(hostcheck)
        print('RX34 v3.2 |',name,'| BF16 | cap',c.CAPS[kind],'| Python',version,'| SGT',rx_now(),flush=True)
        if not os.path.ismount(mount):
            drive.mount(str(mount),timeout_ms=300000)
        c.need(os.path.ismount(mount) and root.is_dir(),'Drive mount')
        mounted = True
        clean_start(root,w,store)
        approve_replacement(root,kind,store,c)
        worker.parents()
        latest,_ = limits(kind,time.time())
        print('RX34 | 四份父数据通过文件核对 | B0 256、BL 208、BF 256 | 当前预计停止开组时间',stamp(latest),
              '| 单运行时，按时钟停。确认后才安装、下载并生成。',flush=True)
        if input('仅输入 RXGO 确认三条件运行，其他输入退出并请求释放 GPU。').strip() != 'RXGO':
            print('RX34 | 未授权，未启动。',flush=True)
            return
        go = time.time()
        end,hard = limits(kind,go)
        lease.arm(hard)
        clean_start(root,w,store)
        cfg = dict(release='3.2', replacement_of=RX_PREVIOUS, excluded_hold_sha256=RX_HOLD_SHA,
                   replacement_rule='one full replay of frozen plan, prior 255 excluded; no pooled claims',
                   run_id=uuid.uuid4().hex,session_id=uuid.uuid4().hex,supervisor=os.getpid(),format=c.FORMAT,
                   plan=c.PLAN_SHA,deadline=end,hard_stop=hard,cap=c.CAPS[kind],arms=c.ARMS['RXGO'],gpu=name,
                   gpu_kind=kind,work_start=go,started_sgt=stamp(go),payload_ac31=BINDING_AC31,
                   payload_rx34=BINDING_RX34,base_python=version)
        print('RX34 | 停开组',stamp(end),'| 读出截止',stamp(end+worker.F_GRACE),'| 释放看门狗',stamp(hard),flush=True)
        reserve(w,d,cfg,store,c)
        env = environment(src,w,root,base)
        def ready():
            worker.guard({k:v for k,v in cfg.items() if k!='supervisor'})
            c.need(os.path.ismount(mount),'mount lost')
            assert_owner(w,d,cfg,store,c)
        for phase in ('install','download'):
            setup_phase(phase,env,src,w,end,ready)
        c.need(time.time()<end and not store.present(d/'STOP') and os.path.ismount(mount),'STOP or expired')
        run_worker(src,w,d,cfg,env,worker,store,c)
        c.need(os.path.ismount(mount),'mount lost before export')
        export(src,w,d,cfg,worker,store,c)
        assert_owner(w,d,cfg,store,c)
        (d/'ACTIVE').unlink()
    except BaseException as exc:
        if cfg is not None:
            try:
                lease.arm(min(cfg['hard_stop'],time.time()+10*60))
                incident(w,d,cfg,store,c,exc)
            except BaseException as failure:
                print('RX34 HOLD | 故障快照未确认，请保留云盘现有文件。',type(failure).__name__,flush=True)
        raise
    finally:
        try:
            if mounted and os.path.ismount(mount):
                until = cfg['hard_stop'] if cfg else RX_LIMIT
                lease.arm(min(time.time()+240,until))
                drive.flush_and_unmount()
                print('RX34 | Drive flush returned',rx_now(),flush=True)
        except BaseException as exc:
            print('RX34 HOLD | 无法确认远端持久化。',type(exc).__name__,flush=True)
        finally:
            lease.release()
