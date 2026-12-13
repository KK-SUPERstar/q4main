"""Authenticated OpenAI-compatible gateway for the notebook's public port."""
import argparse
import hmac
import http.client
import json
import socket
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

PAGE = r"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Qwen4 API</title><style>
body{font:16px system-ui;max-width:850px;margin:40px auto;padding:0 20px;background:#f7f8fa;color:#17212d}
textarea,input{box-sizing:border-box;width:100%;padding:12px;border:1px solid #ccd3dc;border-radius:8px;font:inherit;margin:8px 0 18px}
textarea{min-height:110px}button{background:#1358c8;color:white;border:0;border-radius:8px;padding:12px 22px;cursor:pointer}
button:disabled{opacity:.5}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:white;padding:20px;border:1px solid #dde2e9;border-radius:10px}
code{overflow-wrap:anywhere}.hint{color:#586476;font-size:14px}</style>
<h1>Qwen4 OpenAI API</h1><p>Model: <code>qwen4</code></p>
<p>Base URL: <code id="base"></code> <button id="copy" type="button">Copy</button></p>
<label>API Key<input id="key" type="password" autocomplete="off" placeholder="Paste your API Key"></label>
<label>Message<textarea id="prompt"></textarea></label>
<button id="send">Send</button><p class="hint" id="status">One request at a time; other requests queue. MTP enabled.</p>
<pre id="out">Ready</pre>
<script>
const prefix=location.pathname.endsWith('/')?location.pathname:location.pathname+'/';
const base=location.origin+prefix+'v1';
document.getElementById('base').textContent=base;
document.getElementById('prompt').value='\u8bf7\u7528\u4e2d\u6587\u7b80\u77ed\u4ecb\u7ecd\u4e00\u4e0b\u4f60\u81ea\u5df1\u3002';
document.getElementById('copy').onclick=()=>navigator.clipboard.writeText(base).catch(()=>{});
document.getElementById('send').onclick=async()=>{
const btn=document.getElementById('send'),out=document.getElementById('out'),status=document.getElementById('status');
const key=document.getElementById('key').value.trim(),prompt=document.getElementById('prompt').value.trim();
if(!key||!prompt){out.textContent='Enter an API Key and a message.';return;}
btn.disabled=true;out.textContent='';status.textContent='Waiting for response...';
let reasoning='',answer='';
try{
const response=await fetch(base+'/chat/completions',{method:'POST',headers:{'Content-Type':'application/json','Authorization':'Bearer '+key},
body:JSON.stringify({model:'qwen4',messages:[{role:'user',content:prompt}],stream:true,max_tokens:512,temperature:0.7,chat_template_kwargs:{enable_thinking:false}})});
if(!response.ok)throw new Error('HTTP '+response.status+': '+await response.text());
const reader=response.body.getReader(),decoder=new TextDecoder();let buffer='';
for(;;){const part=await reader.read();if(part.done)break;buffer+=decoder.decode(part.value,{stream:true});
let end;while((end=buffer.indexOf('\n'))>=0){const line=buffer.slice(0,end).trim();buffer=buffer.slice(end+1);
if(!line.startsWith('data:'))continue;const data=line.slice(5).trim();if(data==='[DONE]')continue;
const obj=JSON.parse(data);if(obj.error)throw new Error(JSON.stringify(obj.error));
const delta=obj.choices?.[0]?.delta||{};reasoning+=delta.reasoning_content||delta.reasoning||'';answer+=delta.content||'';
out.textContent=(reasoning?'[Reasoning]\n'+reasoning+'\n\n':'')+answer;
status.textContent='Receiving response...';}}
status.textContent='Complete';
}catch(error){out.textContent=String(error);status.textContent='Request failed';}
finally{btn.disabled=false;}
};
</script></html>"""

HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
       "te", "trailer", "transfer-encoding", "upgrade", "host", "content-length"}

class Gateway(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    api_key = ""
    backend_port = 8101

    def log_message(self, fmt, *args):
        # Request headers, credentials and message bodies are never logged.
        print("%s %s" % (self.address_string(), fmt % args), flush=True)

    def reply(self, code, body, content_type="application/json; charset=utf-8"):
        if isinstance(body, dict):
            body = json.dumps(body).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def handle_api(self):
        parsed = urlsplit(self.path)
        marker = parsed.path.find("/v1/")
        if marker < 0:
            if self.command == "GET" and parsed.path.endswith("/"):
                return self.reply(200, PAGE, "text/html; charset=utf-8")
            if self.command == "GET" and parsed.path == "/health":
                try:
                    conn = http.client.HTTPConnection("127.0.0.1", self.backend_port, timeout=2)
                    conn.request("GET", "/health")
                    resp = conn.getresponse()
                    status = resp.status
                    resp.read()
                    conn.close()
                    return self.reply(status, {"ready": status == 200})
                except OSError:
                    return self.reply(503, {"ready": False})
            return self.reply(404, {"error": {"message": "Only /v1 API routes are exposed"}})
        supplied = self.headers.get("Authorization", "")
        expected = "Bearer " + self.api_key
        if not hmac.compare_digest(supplied.encode(), expected.encode()):
            return self.reply(401, {"error": {"message": "Invalid API key", "type": "authentication_error"}})
        if self.headers.get("Transfer-Encoding"):
            return self.reply(400, {"error": {"message": "Use a Content-Length request body"}})
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            return self.reply(400, {"error": {"message": "Invalid Content-Length"}})
        if size < 0 or size > 16 * 1024 * 1024:
            return self.reply(413, {"error": {"message": "Request body is too large"}})
        body = self.rfile.read(size)
        path = parsed.path[marker:] + (("?" + parsed.query) if parsed.query else "")
        headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
        headers["Connection"] = "close"
        conn = http.client.HTTPConnection("127.0.0.1", self.backend_port, timeout=300)
        sent = False
        try:
            conn.request(self.command, path, body=body, headers=headers)
            response = conn.getresponse()
            self.send_response(response.status)
            for key, value in response.getheaders():
                if key.lower() not in HOP:
                    self.send_header(key, value)
            self.send_header("Connection", "close")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.close_connection = True
            sent = True
            while True:
                chunk = response.read1(65536)
                if not chunk:
                    break
                self.wfile.write(chunk)
                self.wfile.flush()
        except (OSError, http.client.HTTPException, socket.timeout):
            if not sent:
                self.reply(503, {"error": {"message": "Model service is loading or unavailable; retry shortly"}})
        finally:
            conn.close()

    do_GET = handle_api
    do_POST = handle_api
    do_DELETE = handle_api
    do_PUT = handle_api
    do_PATCH = handle_api

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    Gateway.api_key = config["api_key"]
    Gateway.backend_port = config.get("backend_port", 8101)
    server = ThreadingHTTPServer(("0.0.0.0", config.get("public_port", 6666)), Gateway)
    print("OpenAI gateway listening on port %s" % server.server_port, flush=True)
    server.serve_forever()

if __name__ == "__main__":
    main()
