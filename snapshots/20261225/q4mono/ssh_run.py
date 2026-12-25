import os, sys, paramiko, time
host=os.environ.get("Q4_SSH_HOST", "[REDACTED_Q4_SSH_ENDPOINT]"); port=int(os.environ.get("Q4_SSH_PORT", "[REDACTED_PORT]"))
user=os.environ.get("Q4_SSH_USER", "libaibai2.2135999996993581058"); pw=os.environ.get("Q4_SSH_PASSWORD", "")
def conn():
    for i in range(5):
        try:
            c=paramiko.SSHClient(); c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            c.connect(host,port=port,username=user,password=pw,timeout=25,banner_timeout=25,auth_timeout=25)
            return c
        except Exception as e:
            print("retry",i,e,flush=True); time.sleep(4)
    raise SystemExit("ssh failed")
if __name__=="__main__":
    c=conn()
    if sys.argv[1]=="put":
        sftp=c.open_sftp()
        for local,remote in zip(sys.argv[2::2],sys.argv[3::2]):
            sftp.put(local,remote); print("PUT",local,remote)
        sftp.close()
    elif sys.argv[1]=="run":
        cmd=sys.argv[2]
        stdin,stdout,stderr=c.exec_command(cmd,timeout=600)
        out=stdout.read().decode('utf-8','replace'); err=stderr.read().decode('utf-8','replace')
        rc=stdout.channel.recv_exit_status()
        print(out); print(err,file=sys.stderr); sys.exit(rc)
    c.close()
