"""Start the validated MTP backend and authenticated notebook gateway."""
import json,os,secrets,subprocess,time,urllib.request
from pathlib import Path
D=Path("/root/private_data/q4tmp/openai_experience_6666")
ROOT=Path("/root/private_data/q4main")
def main():
    D.mkdir(parents=True,exist_ok=True)
    access=D/"access.json"
    if not access.exists():
        config=dict(api_key="sk-qwen4-"+secrets.token_hex(24),model="qwen4",public_port=6666,backend_port=8101)
        fd=os.open(access,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        with os.fdopen(fd,"w") as f:json.dump(config,f,indent=2)
    config=json.loads(access.read_text());os.chmod(access,0o600)
    # Refuse duplicate listeners; a live matching service is an idempotent no-op.
    try:
        req=urllib.request.Request("http://127.0.0.1:6666/v1/models",headers={"Authorization":"Bearer "+config["api_key"]})
        with urllib.request.urlopen(req,timeout=2) as response:
            if response.status==200:
                print("OpenAI API is already running on port 6666",flush=True)
                return
    except Exception:
        pass
    import socket
    for port in (config["public_port"],config["backend_port"]):
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1",port))==0:
                raise RuntimeError("Port "+str(port)+" already has a listener; inspect the running service")
    launch=(ROOT/"tools/serve_tp2_decode.sh").read_text()
    assert launch.count("--port 8101")==1
    launch=launch.replace("--port 8101","--host 127.0.0.1 --port 8101")
    compat="/root/private_data/qwen4_vllm/model_qwen4_exp/tokenizer-compat"
    metadata=Path(compat)/"config.json"
    if not metadata.exists():
        import shutil
        shutil.copy2(Path(compat).parent/"config.json",metadata)
    launch=launch.rstrip()+" --tokenizer "+compat+" --chat-template "+compat+"/chat_template.jinja --enable-auto-tool-choice --tool-call-parser qwen3_xml\n"
    (D/"serve_backend.sh").write_text(launch)
    env=os.environ.copy();env["VLLM_API_KEY"]=config["api_key"];env["PYTHONUNBUFFERED"]="1"
    procs=[]
    for name,cmd in (("gateway",["python3",str(ROOT/"tools/openai_experience_gateway.py"),"--config",str(access)]),("backend",["bash",str(D/"serve_backend.sh")])):
        with (D/(name+".log")).open("w") as log:
            proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
        (D/(name+".pid")).write_text(str(proc.pid));procs.append((name,proc))
        print(name+" pid="+str(proc.pid),flush=True)
    for _ in range(240):
        for name,proc in procs:
            if proc.poll() is not None:raise RuntimeError(name+" exited with "+str(proc.returncode))
        try:
            with urllib.request.urlopen("http://127.0.0.1:6666/health",timeout=2) as r:
                if r.status==200:
                    (D/"ready").write_text("ready");print("READY",flush=True);return
        except Exception:pass
        time.sleep(5)
    raise RuntimeError("Startup timed out; inspect backend.log")
if __name__=="__main__":main()
