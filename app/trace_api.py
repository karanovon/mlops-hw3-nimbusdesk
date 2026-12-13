from fastapi import APIRouter
from fastapi.responses import HTMLResponse

router = APIRouter()

PAGE = '''<!doctype html><html lang="ru"><meta charset="utf-8">
<title>NimbusDesk — трассы</title>
<style>body{font:16px system-ui;max-width:1100px;margin:32px auto;padding:16px}input{padding:8px;width:340px}button{padding:8px}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f5f5f5;padding:16px}summary{cursor:pointer;padding:8px}#error{color:#a00}</style>
<h1>Трасса запроса</h1><p>Введите свой токен и request_id. Токен используется только для запросов API и не сохраняется браузером.</p>
<p><input id="token" type="password" autocomplete="off" placeholder="Bearer token"></p>
<p><input id="requestId" placeholder="request_id"><button id="open">Открыть</button></p>
<p id="error"></p><div id="result"></div><script>
document.getElementById('open').onclick=async()=>{
  const error=document.getElementById('error'),root=document.getElementById('result');
  error.textContent='';root.replaceChildren();
  const id=document.getElementById('requestId').value.trim();
  if(!/^[a-f0-9-]{36}$/i.test(id)){error.textContent='Нужен UUID запроса';return}
  const headers={Authorization:'Bearer '+document.getElementById('token').value.trim()};
  try{
    const [state,trace]=await Promise.all(['/requests/'+id,'/requests/'+id+'/events'].map(async path=>{
      const response=await fetch(path,{headers,cache:'no-store'});
      if(!response.ok)throw Error('HTTP '+response.status);return response.json();
    }));
    const pre=document.createElement('pre');pre.textContent=JSON.stringify(state,null,2);root.append(pre);
    for(const row of trace.events){const item=document.createElement('details'),label=document.createElement('summary'),body=document.createElement('pre');
      label.textContent=Math.round(row.elapsed_ms)+' мс — '+row.event_type;
      body.textContent=JSON.stringify(row.payload,null,2);item.append(label,body);root.append(item)}
  }catch(e){error.textContent=e.message}
};
</script></html>'''


@router.get('/trace-viewer', response_class=HTMLResponse, include_in_schema=False)
async def viewer():
    return HTMLResponse(PAGE, headers={'Cache-Control': 'no-store', 'Referrer-Policy': 'no-referrer'})
