# LSC Vision AI — interfaz HTML5 para Google Colab.
# Ejecutar con exec(..., globals()) en el cuaderno 06, después de cargar modelos.

def instalar_interfaz_lsc(ctx):
    import base64, contextlib, io, json, math, subprocess, tempfile, time, uuid
    from pathlib import Path
    import numpy as np
    from google.colab import output
    from IPython.display import HTML, JSON, display

    requeridos = ['ROOT', 'df', 'cargar_participante', 'reconocer_final', 'lsc']
    faltantes = [k for k in requeridos if k not in ctx]
    if faltantes:
        raise RuntimeError('Faltan variables o funciones: '+', '.join(faltantes)+'. Ejecuta las celdas de preparación del cuaderno 06.')
    root = Path(ctx['ROOT'])
    metadata = ctx['df']
    muestras = {}
    filas = {}
    pesos = {}
    for p in range(5):
        subset = metadata[(metadata['participant_id'] == p) & (metadata['repetition_id'] == 3)].sort_values('class_id')
        if len(subset) != 50 or subset['class_id'].nunique() != 50:
            raise RuntimeError(f'Metadatos de P{p}: se esperaban 50 clases de la repetición 3.')
        muestras[str(p)] = []
        for _, fila in subset.iterrows():
            vid = str(fila['video_id'])
            filas[(p, vid)] = fila
            muestras[str(p)].append({'id': vid, 'name': str(fila['class_name']), 'class_id': int(fila['class_id'])})
        carpeta = root/'checkpoints'/'ensemble_profundo_final'/f'participante_{p}'
        conf = json.loads((carpeta/'configuracion.json').read_text(encoding='utf-8'))
        if conf['metodo'] != 'fine_tuning_profundo' or conf['ejemplos_por_sena'] != 3:
            raise RuntimeError(f'Configuración inesperada de P{p}.')
        pesos[str(p)] = [float(conf['pesos'][conf['orden_modelos'].index(m)]) for m in ['geometrico','visual','multimodal']]
    callback = 'lscvision_'+uuid.uuid4().hex
    def fila_valida(p, vid):
        p = int(p)
        if (p, str(vid)) not in filas:
            raise ValueError('La muestra no corresponde al participante y repetición seleccionados.')
        return filas[(p, str(vid))]

    def responder(fn):
        def wrapper(*args):
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    valor = fn(*args)
                return JSON({'ok': True, **valor})
            except Exception as exc:
                return JSON({'ok': False, 'error': f'{type(exc).__name__}: {exc}'})
        return wrapper

    def preview(p, vid):
        fila = fila_valida(p, vid)
        entrada = root/str(fila['video_path'])
        with tempfile.TemporaryDirectory() as tmp:
            salida = Path(tmp)/'preview.mp4'
            subprocess.run(['ffmpeg','-nostdin','-y','-loglevel','error','-i',str(entrada),'-t','20','-vf','scale=640:-2','-an','-c:v','libx264','-preset','ultrafast','-crf','26','-pix_fmt','yuv420p','-movflags','+faststart',str(salida)],check=True,capture_output=True,timeout=60)
            if salida.stat().st_size > 5*1024*1024:
                raise ValueError('Vista previa demasiado grande; el reconocimiento puede continuar.')
            return {'video':base64.b64encode(salida.read_bytes()).decode('ascii')}

    def recognize(p, modo, vid):
        p = int(p)
        if p not in range(5) or modo not in ('npz','avi'):
            raise ValueError('Modo o participante no válido.')
        fila = fila_valida(p,vid)
        config = ctx.get('CONFIG_FINAL',{})
        if ctx.get('PARTICIPANTE_DEMO') != p or config.get('metodo')!='fine_tuning_profundo' or config.get('ejemplos_por_sena')!=3 or not ctx.get('MODELOS_FINALES'):
            ctx['cargar_participante'](p)
        inicio = time.perf_counter()
        if modo=='npz':
            with np.load(root/str(fila['geo_path']),allow_pickle=False) as g, np.load(root/str(fila['visual_path']),allow_pickle=False) as v:
                if not np.array_equal(g['indices'],v['indices']): raise ValueError('Índices temporales de los NPZ no coinciden.')
                resultado = ctx['reconocer_final'](g['features'],v['features'])
            total = time.perf_counter()-inicio
        else:
            resultado, _ = ctx['lsc'].reconocer_archivo(root/str(fila['video_path']),ctx['reconocer_final'])
            total = float(resultado['tiempo_total_s'])
        return {'participante':p,'modo':modo,'video_id':str(vid),
                'sena':str(resultado['sena']),'puntuacion':float(resultado['puntuacion']),
                'top3':[{'sena':str(x['sena']),'puntuacion':float(x['puntuacion'])} for x in resultado['top3']],
                'real':str(fila['class_name']),'correcto':int(resultado['class_id'])==int(fila['class_id']),
                'total_s':float(total),'tiempo_ms':float(resultado['tiempo_ms']),
                'geometria_s':None if modo=='npz' else float(resultado['geometria_s']),
                'visual_s':None if modo=='npz' else float(resultado['visual_s']),
                'pesos':pesos[str(p)]}

    for name,fn in [('preview',preview),('recognize',recognize)]:
        output.register_callback(callback+'.'+name,responder(fn))
    config = {'samples':muestras,'weights':pesos,'callback':callback,'preview':False}
    # Escapar caracteres que podrían cerrar el bloque script.
    datos = json.dumps(config,ensure_ascii=True).replace('<','\\u003c').replace('>','\\u003e').replace('&','\\u0026')
    # La salida normal de Colab sigue disponible aunque falle el proxy.
    try:
        url = _lsc_servidor_presentacion(ctx, config, preview, recognize, output)
    except Exception as exc:
        url = None
        print('Pestaña independiente no disponible:', exc)
    config['presentation_url'] = url
    datos = _lsc_json_script(config)
    display(HTML(_LSC_HTML.replace('__LSC_CONFIG__', datos)))
    if url:
        from html import escape
        display(HTML('<p><a target="_blank" rel="noopener noreferrer" href="'+escape(url,quote=True)+'">Abrir LSC Vision AI en una pestaña independiente</a></p>'))





def _lsc_json_script(config):
    import json
    return json.dumps(config, ensure_ascii=True).replace('<', r'\u003c').replace('>', r'\u003e').replace('&', r'\u0026')


def _lsc_servidor_presentacion(ctx, config, preview, recognize, output):
    import json, secrets, threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import urlsplit, urljoin

    # Detener únicamente el servidor anterior de esta misma interfaz.
    anterior = ctx.pop('_LSC_PRESENTATION_SERVER', None)
    if anterior is not None:
        anterior.shutdown()
        anterior.server_close()
    token = secrets.token_urlsafe(24)
    ruta = '/' + token + '/'
    config_web = dict(config, standalone=True, presentation_url=None)
    contenido = ('<!doctype html><html lang="es"><head><meta charset="utf-8">'
                 '<meta name="viewport" content="width=device-width,initial-scale=1">'
                 '<meta name="referrer" content="no-referrer"><title>LSC Vision AI</title>'
                 '<style>html,body{margin:0;background:#09111e;min-height:100%;}</style></head><body>'
                 + _LSC_HTML.replace('__LSC_CONFIG__', _lsc_json_script(config_web))
                 + '</body></html>').encode('utf-8')
    candado = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass
        def enviar(self, status, datos, tipo):
            self.send_response(status)
            self.send_header('Content-Type', tipo)
            self.send_header('Content-Length', str(len(datos)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('x-colab-notebook-cache-control', 'no-cache')
            self.send_header('Referrer-Policy', 'no-referrer')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            self.wfile.write(datos)
        def do_GET(self):
            if urlsplit(self.path).path != ruta:
                self.enviar(404, b'Not found', 'text/plain')
                return
            self.enviar(200, contenido, 'text/html; charset=utf-8')
        def do_POST(self):
            if urlsplit(self.path).path != ruta+'api':
                self.enviar(404, b'Not found', 'text/plain')
                return
            try:
                if self.headers.get('Content-Type','').split(';')[0] != 'application/json':
                    raise ValueError('Formato no permitido.')
                if self.headers.get('Sec-Fetch-Site') == 'cross-site':
                    raise ValueError('Solicitud de otro sitio no permitida.')
                n = int(self.headers.get('Content-Length','0'))
                if not 0 < n <= 4096:
                    raise ValueError('Solicitud inválida.')
                data = json.loads(self.rfile.read(n))
                action, args = data['action'], data['args']
                fn = {'preview':preview, 'recognize':recognize}[action]
                if not isinstance(args,list) or len(args) != (2 if action=='preview' else 3):
                    raise ValueError('Argumentos inválidos.')
                with candado:
                    result = {'ok':True, **fn(*args)}
            except Exception as exc:
                result = {'ok':False, 'error':f'{type(exc).__name__}: {exc}'}
            self.enviar(200, json.dumps(result,ensure_ascii=False).encode('utf-8'), 'application/json; charset=utf-8')

    servidor = ThreadingHTTPServer(('127.0.0.1',0), Handler)
    threading.Thread(target=servidor.serve_forever, daemon=True).start()
    ctx['_LSC_PRESENTATION_SERVER'] = servidor
    port = servidor.server_address[1]
    try:
        base = output.eval_js(f'google.colab.kernel.proxyPort({port}, {{cache:false}})')
        if not isinstance(base,str) or not base.startswith('https://'):
            raise RuntimeError('Colab no devolvió una URL segura.')
        return urljoin(base.rstrip('/')+'/', token+'/')
    except Exception:
        servidor.shutdown()
        servidor.server_close()
        ctx.pop('_LSC_PRESENTATION_SERVER',None)
        raise

_LSC_HTML = '<div id="lsc-app" lang="es">\n<style>\n#lsc-app{--bg:#09111e;--panel:#101e30;--line:#26394c;--muted:#9ab0c6;--ink:#f0f6ff;--cyan:#6de7dd;--blue:#81aaff;--gold:#f4c77b;font:14px/1.5 system-ui,-apple-system,BlinkMacSystemFont,\'Segoe UI\',sans-serif;color:var(--ink);background:radial-gradient(ellipse at 70% 0,#142e45 0,transparent 48%),var(--bg);padding:24px;border-radius:20px;box-sizing:border-box;max-width:1420px;margin:0 auto;text-align:left;color-scheme:dark}#lsc-app:fullscreen{overflow:auto;max-width:none;border-radius:0}#lsc-app *{box-sizing:border-box}#lsc-app h1,#lsc-app h2,#lsc-app h3,#lsc-app p{margin:0}#lsc-app button,#lsc-app select,#lsc-app input{font:inherit}#lsc-app button{cursor:pointer;border:1px solid var(--line);border-radius:10px;background:#182a40;color:var(--ink);padding:10px 14px;font-weight:650}#lsc-app button:hover:not(:disabled){border-color:var(--cyan);background:#203a50}#lsc-app button:disabled,#lsc-app select:disabled{opacity:.45;cursor:not-allowed}#lsc-app :focus-visible{outline:2px solid var(--cyan);outline-offset:3px}#lsc-app .head{display:flex;justify-content:space-between;align-items:center;gap:16px;margin-bottom:22px}#lsc-app .brand{display:flex;align-items:center;gap:14px}#lsc-app .logo{width:52px;height:52px;display:grid;place-items:center;background:#112e3b;border:1px solid #326267;border-radius:15px;color:var(--cyan);flex:none}#lsc-app .overline{font-size:10px;font-weight:750;letter-spacing:.17em;text-transform:uppercase;color:var(--cyan)}#lsc-app h1{font-size:clamp(24px,3.1vw,34px);letter-spacing:-.04em;line-height:1.12}#lsc-app .sub{font-size:12px;color:var(--muted);margin-top:5px}#lsc-app .pill{display:inline-flex;align-items:center;gap:7px;border:1px solid #315b5c;border-radius:99px;padding:6px 11px;color:var(--cyan);font-size:11px;white-space:nowrap}#lsc-app .dot{width:7px;height:7px;background:var(--cyan);border-radius:50%;box-shadow:0 0 9px #6de7dd70}#lsc-app .headright{display:flex;align-items:center;gap:8px}#lsc-app .metrics{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin-bottom:20px}#lsc-app .metric{background:#101f31;border:1px solid var(--line);border-radius:13px;padding:14px 16px}#lsc-app .metric strong{font-size:26px;letter-spacing:-.04em;display:block;font-variant-numeric:tabular-nums}#lsc-app .metric span{font-size:11px;color:var(--muted)}#lsc-app .metric small{font-size:10px;color:var(--cyan);display:block;margin-top:3px}#lsc-app .layout{display:grid;grid-template-columns:minmax(220px,.85fr) minmax(260px,1.35fr) minmax(230px,1fr);gap:14px;align-items:stretch}#lsc-app .panel{background:linear-gradient(150deg,#132236,#0e1b2c);border:1px solid var(--line);border-radius:16px;padding:17px;min-width:0}#lsc-app .section{display:flex;align-items:center;gap:9px;margin-bottom:16px}#lsc-app .num{font-size:10px;color:var(--cyan);padding:4px 7px;border:1px solid #2c555d;border-radius:6px;font-weight:750}#lsc-app h2{font-size:15px;letter-spacing:-.015em}#lsc-app label.field{display:block;color:#c7d7e8;font-size:11px;font-weight:700;letter-spacing:.04em;text-transform:uppercase;margin:13px 0 7px}#lsc-app select{width:100%;background:#0a1625;border:1px solid #34495f;color:var(--ink);padding:10px;border-radius:9px;text-overflow:ellipsis}#lsc-app .mode{display:flex;flex-direction:column;gap:7px}#lsc-app .mode label{position:relative;display:flex;gap:9px;align-items:center;padding:10px;border:1px solid var(--line);border-radius:10px;background:#0b1828;cursor:pointer}#lsc-app .mode label:has(input:checked){border-color:#55b9bc;background:#102d38}#lsc-app input[type=radio],#lsc-app input[type=checkbox]{accent-color:var(--cyan)}#lsc-app .mode b{display:block;font-size:12px}#lsc-app .mode small{color:var(--muted);font-size:10px;display:block}#lsc-app .checkline{display:flex;align-items:center;gap:6px;font-size:11px;color:var(--muted);margin-top:8px}#lsc-app .row{display:flex;gap:8px;align-items:center;flex-wrap:wrap}#lsc-app .smallbtn{font-size:11px;padding:8px 10px;flex:1}#lsc-app .primary{width:100%;margin-top:16px;background:linear-gradient(110deg,#6de7dd,#8beac5);border-color:transparent;color:#092229;padding:13px 12px;box-shadow:0 7px 24px #4bc9b51e}#lsc-app .primary:hover:not(:disabled){background:#b0f9ec;color:#092229}#lsc-app .hint{font-size:11px;color:var(--muted);margin-top:9px}#lsc-app .stage{position:relative;aspect-ratio:16/10;min-height:170px;background:radial-gradient(ellipse at center,#173249,#07101c 78%);border:1px solid #30445b;border-radius:12px;overflow:hidden;display:grid;place-items:center}#lsc-app .stage video{width:100%;height:100%;position:absolute;inset:0;object-fit:contain;background:#050b12}#lsc-app .placeholder{text-align:center;color:var(--muted);padding:16px}#lsc-app .placeholder svg{display:block;margin:0 auto 10px;color:#7ab8d1}#lsc-app .placeholder strong{display:block;color:#d7e6f5;font-size:13px}#lsc-app .placeholder small{font-size:10px}#lsc-app [hidden]{display:none!important}#lsc-app .video-meta{display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;margin-top:10px;color:var(--muted);font-size:11px;overflow-wrap:anywhere}#lsc-app .pipeline{display:grid;grid-template-columns:1fr 1fr;gap:7px;margin-top:15px}#lsc-app .node{padding:10px;border:1px solid #2a4158;background:#0a1929;border-radius:10px;min-width:0}#lsc-app .node span{display:block;font-size:10px;color:var(--muted)}#lsc-app .node b{font-size:12px}#lsc-app .node.full{grid-column:1/-1;display:flex;justify-content:space-between;align-items:center;gap:8px}#lsc-app .weights{display:flex;gap:4px;margin:10px 0 4px;height:6px;border-radius:4px;overflow:hidden;background:#27374b}#lsc-app .weights i{display:block;transition:width .25s}#lsc-app .legend{display:flex;flex-wrap:wrap;gap:8px;font-size:10px;color:var(--muted)}#lsc-app .legend i{display:inline-block;width:7px;height:7px;border-radius:2px;margin-right:4px}#lsc-app .prediction{padding:17px 12px;border:1px solid #2b575d;border-radius:12px;background:radial-gradient(ellipse at 50% 0,#163d44,#10202e);min-height:130px;text-align:center;display:flex;flex-direction:column;justify-content:center}#lsc-app .prediction .word{font-size:clamp(22px,3vw,32px);font-weight:800;letter-spacing:-.035em;overflow-wrap:anywhere;color:var(--cyan);line-height:1.15;margin:9px 0}#lsc-app .prediction .score{font-size:13px;color:#c8e8eb;font-variant-numeric:tabular-nums}#lsc-app .toplist{margin-top:14px;display:grid;gap:11px}#lsc-app .topline{display:flex;justify-content:space-between;gap:8px;font-size:12px}#lsc-app .topline span:first-child{overflow-wrap:anywhere}#lsc-app .track{height:6px;border-radius:5px;background:#25384b;margin-top:5px;overflow:hidden}#lsc-app .fill{height:100%;background:linear-gradient(90deg,#4eb8ca,#75ead6);border-radius:5px;transition:width .4s ease}#lsc-app .statgrid{display:grid;grid-template-columns:1fr 1fr;gap:7px;margin-top:15px}#lsc-app .stat{padding:9px;background:#0a1727;border:1px solid var(--line);border-radius:8px}#lsc-app .stat span{display:block;font-size:10px;color:var(--muted)}#lsc-app .stat b{font-size:16px;font-variant-numeric:tabular-nums}#lsc-app .verify{border:1px solid #33485e;border-radius:9px;margin-top:11px;padding:9px;color:var(--muted);font-size:11px;overflow-wrap:anywhere}#lsc-app .verify.ok{border-color:#397a68;color:#9cf2cc}#lsc-app .verify.bad{border-color:#925e54;color:#ffc0aa}#lsc-app .status{margin-top:14px;background:#0d1929;border:1px solid var(--line);padding:12px 15px;border-radius:11px;display:flex;align-items:center;gap:12px;min-height:50px}#lsc-app .status #lsc-status{flex:1;font-size:12px;color:#c9d9e9}#lsc-app .status #lsc-elapsed{font-variant-numeric:tabular-nums;font-size:12px;color:var(--cyan)}#lsc-app .spinner{width:17px;height:17px;border:2px solid #2d465b;border-top-color:var(--cyan);border-radius:50%;animation:lsc-spin 1s linear infinite;flex:none}@keyframes lsc-spin{to{transform:rotate(360deg)}}#lsc-app .bottom{display:grid;grid-template-columns:1fr 1.1fr;gap:14px;margin-top:14px}#lsc-app .research{display:grid;gap:8px}#lsc-app .rline{display:grid;grid-template-columns:minmax(110px,1fr) 1fr 45px;gap:8px;align-items:center;font-size:11px}#lsc-app .rline .track{margin:0}#lsc-app .rline b{text-align:right;font-variant-numeric:tabular-nums}#lsc-app .historywrap{overflow:auto;max-height:245px}#lsc-app table{border-collapse:collapse;width:100%;font-size:11px;text-align:left}#lsc-app th{font-weight:650;color:var(--muted)}#lsc-app td,#lsc-app th{padding:9px 6px;border-bottom:1px solid #26394c;white-space:nowrap}#lsc-app .foot{font-size:10px;color:var(--muted);padding:16px 2px 0;display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px}#lsc-app .upload{background:#0b1828;border:1px dashed #45617b;padding:12px;border-radius:10px;margin-top:11px}#lsc-app input[type=file]{max-width:100%;font-size:11px}#lsc-app .previewnotice{padding:10px 14px;border:1px solid #755a36;background:#302718;color:#ffda98;border-radius:10px;margin-bottom:14px;font-size:12px}#lsc-app .muted{color:var(--muted)}@media(max-width:1000px){#lsc-app .layout{grid-template-columns:minmax(210px,.8fr) minmax(260px,1.2fr)}#lsc-app .results{grid-column:1/-1}#lsc-app .resultbody{display:grid;grid-template-columns:1fr 1fr;gap:14px}#lsc-app .toplist{margin-top:0}}@media(max-width:650px){#lsc-app{padding:14px;border-radius:12px}#lsc-app .head{align-items:flex-start;flex-direction:column}#lsc-app .metrics{grid-template-columns:1fr 1fr}#lsc-app .metric{padding:12px}#lsc-app .layout,#lsc-app .bottom,#lsc-app .resultbody{grid-template-columns:1fr}#lsc-app .results{grid-column:auto}#lsc-app .toplist{margin-top:10px}}@media(prefers-reduced-motion:reduce){#lsc-app *{animation:none!important;transition:none!important}}\n#lsc-app h1,#lsc-app h2,#lsc-app h3{color:var(--ink)!important}#lsc-app .layout{margin-top:4px}#lsc-app .head{margin-bottom:18px}#lsc-app .mode label{color:var(--ink)}\n\n/* Presentación compacta: conserva el contenido y permite desplazamiento si hace falta. */\n#lsc-app:fullscreen{width:100%;height:100%;overflow-y:auto;overflow-x:hidden;max-width:none;margin:0;border-radius:0;}\n@media(min-width:1001px){\n #lsc-app{padding:16px;line-height:1.4;}\n #lsc-app .head{margin-bottom:12px;}\n #lsc-app .logo{width:46px;height:46px;}\n #lsc-app .layout{gap:12px;}\n #lsc-app .panel{padding:13px;}\n #lsc-app .section{margin-bottom:11px;}\n #lsc-app label.field{margin:10px 0 5px;}\n #lsc-app select{padding:8px 9px;}\n #lsc-app .mode{gap:6px;}\n #lsc-app .mode label{padding:8px;}\n #lsc-app .primary{margin-top:11px;padding:11px 10px;}\n #lsc-app .hint{margin-top:6px;}\n #lsc-app .stage{aspect-ratio:auto;height:clamp(170px,28vh,250px);min-height:0;}\n #lsc-app .video-meta{margin-top:7px;}\n #lsc-app .pipeline{margin-top:9px;gap:6px;}\n #lsc-app .node{padding:7px 9px;}\n #lsc-app .weights{margin:8px 0 4px;}\n #lsc-app .prediction{min-height:104px;padding:10px;}\n #lsc-app .verify{margin-top:8px;padding:7px;}\n #lsc-app .toplist{margin-top:9px;gap:8px;}\n #lsc-app .statgrid{margin-top:10px;gap:6px;}\n #lsc-app .stat{padding:7px;}\n #lsc-app .status{margin-top:10px;min-height:38px;padding:8px 12px;}\n #lsc-app .foot{padding:9px 2px 0;}\n}\n@media(min-width:1001px) and (max-height:650px){\n #lsc-app{padding:11px;}\n #lsc-app .head{margin-bottom:7px;}\n #lsc-app .panel{padding:10px;}\n #lsc-app .stage{height:clamp(140px,25vh,180px);}\n}\n\n/* Modo presentación: utiliza el ancho y la altura reales del navegador. */\n#lsc-app.is-presentation,#lsc-app:fullscreen{width:100%;max-width:none;min-height:100vh;margin:0;border-radius:0;display:flex;flex-direction:column;}\n#lsc-app:fullscreen{height:100%;overflow:auto;}\n#lsc-app.is-presentation .layout,#lsc-app:fullscreen .layout{flex:1;}\n@media(min-width:1001px){\n #lsc-app.is-presentation .layout,#lsc-app:fullscreen .layout{grid-template-columns:minmax(220px,.85fr) minmax(260px,1.35fr) minmax(230px,1fr);}\n #lsc-app.is-presentation .layout .panel:nth-child(2),#lsc-app:fullscreen .layout .panel:nth-child(2){display:flex;flex-direction:column;}\n #lsc-app.is-presentation .stage,#lsc-app:fullscreen .stage{flex:1;min-height:140px;height:auto;}\n #lsc-app.is-presentation .stage .placeholder,#lsc-app:fullscreen .stage .placeholder{padding:8px;}\n}\n</style>\n<header class="head"><div class="brand"><div class="logo"><svg viewBox="0 0 44 44" width="34" height="34" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M7 15V7h8m14 0h8v8M37 29v8h-8m-14 0H7v-8"/><path d="M15 26l-3-6c-1-3 2-4 4-1l2 3V11c0-3 3-3 3 0v9-11c0-3 3-3 3 0v11-8c0-3 3-3 3 0v9-5c0-3 3-3 3 0v9c0 6-3 9-8 9-4 0-6-3-7-8z"/></svg></div><div><div class="overline">Laboratorio de inteligencia artificial · LSC50</div><h1>LSC Vision AI<span style="color:var(--cyan)">.</span></h1><p class="sub">Reconocimiento de Lengua de Señas Colombiana</p></div></div><div class="headright"><span class="pill"><i class="dot"></i><span id="lsc-online">Inferencia · sin entrenamiento</span></span><a id="lsc-open-presentation" target="_blank" rel="noopener noreferrer" hidden style="color:var(--cyan);font-size:11px;text-decoration:underline">Abrir presentación</a><button id="lsc-fullscreen" aria-label="Pantalla completa" title="Pantalla completa">⛶</button></div></header>\n<div id="lsc-previewnotice" class="previewnotice" hidden>Vista previa de diseño. Para reconocer señas, ejecuta el archivo Python en la sesión de Google Colab que contiene los modelos.</div>\n<main class="layout"><section class="panel"><div class="section"><span class="num">01</span><h2>Configurar entrada</h2></div><label class="field" for="lsc-person">Ensemble personalizado</label><select id="lsc-person"><option value="0">P0 · Participante 0</option><option value="1">P1 · Participante 1</option><option value="2">P2 · Participante 2</option><option value="3">P3 · Participante 3</option><option value="4">P4 · Participante 4</option></select><label class="field">Modalidad de análisis</label><div class="mode"><label><input type="radio" name="lsc-mode" value="npz" checked><span><b>Rápido · NPZ</b><small>Características preextraídas</small></span></label><label><input type="radio" name="lsc-mode" value="avi"><span><b>Completo · vídeo</b><small>Extracción desde el archivo original</small></span></label></div><div id="lsc-dataset"><label class="field" for="lsc-video">Muestra de evaluación · R3</label><select id="lsc-video"></select><label class="checkline"><input id="lsc-labels" type="checkbox"> Mostrar nombre de la seña</label><div class="row" style="margin-top:9px"><button class="smallbtn" id="lsc-random">↻ Aleatorio</button><button class="smallbtn" id="lsc-preview">▷ Ver vídeo</button></div></div><button id="lsc-run" class="primary">▶ &nbsp; Reconocer seña</button><p id="lsc-modehint" class="hint">La clasificación utiliza los archivos NPZ existentes; no ejecuta los extractores en este modo.</p></section>\n<section class="panel"><div class="section"><span class="num">02</span><h2>Entrada y arquitectura</h2></div><div class="stage"><div id="lsc-placeholder" class="placeholder"><svg viewBox="0 0 80 64" width="84" height="67" fill="none" stroke="currentColor" stroke-width="1.6"><path d="M7 18V7h15m36 0h15v11M73 46v11H58M22 57H7V46"/><circle cx="40" cy="16" r="7"/><path d="M40 23v21m0-12L24 24m16 8 16-8M40 44l-10 9m10-9 10 9"/><circle cx="24" cy="24" r="3"/><circle cx="56" cy="24" r="3"/></svg><strong>Vista previa del vídeo</strong><small>Selecciona una muestra y pulsa Ver vídeo</small></div><video id="lsc-player" controls playsinline preload="metadata" hidden></video></div><div class="video-meta"><span id="lsc-source">Dataset · repetición 3</span><span id="lsc-videoid">—</span></div><div class="pipeline"><div class="node"><span>01 · GEOMETRÍA</span><b>MediaPipe</b><span>32 × 2180</span></div><div class="node"><span>02 · VISIÓN</span><b>C-RADIOv3-B</b><span>32 × 2304</span></div><div class="node full"><div><span>03 · MODELADO TEMPORAL</span><b>3 Transformer Encoder</b></div><span>G / V / M</span></div><div class="node full"><div><span>04 · FUSIÓN DE DECISIONES</span><b>Ensemble ponderado</b></div><span id="lsc-active">P0</span></div></div><div class="weights"><i id="lsc-w0" style="background:#6de7dd"></i><i id="lsc-w1" style="background:#81aaff"></i><i id="lsc-w2" style="background:#f4c77b"></i></div><div class="legend"><span><i style="background:#6de7dd"></i>Geo <b id="lsc-wl0">—</b></span><span><i style="background:#81aaff"></i>Visual <b id="lsc-wl1">—</b></span><span><i style="background:#f4c77b"></i>Multi <b id="lsc-wl2">—</b></span></div></section>\n<section class="panel results"><div class="section"><span class="num">03</span><h2>Resultado del reconocimiento</h2></div><div class="resultbody"><div><div class="prediction"><div class="overline">Predicción principal</div><div id="lsc-word" class="word">—</div><div id="lsc-score" class="score">Sin analizar</div></div><div id="lsc-verify" class="verify">La etiqueta real se mostrará después de la predicción.</div></div><div><label class="field" style="margin-top:0">Top 3 · puntuaciones del modelo</label><div id="lsc-top" class="toplist"></div><div class="statgrid"><div class="stat"><span>Procesamiento</span><b id="lsc-time">—</b></div><div class="stat"><span>Inferencia</span><b id="lsc-infer">—</b></div><div class="stat"><span>Geometría</span><b id="lsc-geo">—</b></div><div class="stat"><span>Visión</span><b id="lsc-vis">—</b></div></div><p class="hint" id="lsc-timing-note">Los tiempos de extracción solo se miden al procesar vídeos.</p></div></div></section></main>\n<div class="status" role="status" aria-live="polite"><span id="lsc-spinner" class="spinner" hidden></span><span id="lsc-readydot" class="dot"></span><span id="lsc-status">Preparado. Selecciona un participante y una muestra.</span><span id="lsc-elapsed"></span></div>\n<footer class="foot"><span>Universidad Nacional de Colombia · Sede de La Paz · Ingeniería Mecatrónica</span><span>Prototipo experimental · LSC aislada · Modelos congelados</span></footer>\n<script>\n(function(){\'use strict\';\nconst cfg=__LSC_CONFIG__; const root=document.getElementById(\'lsc-app\');const $=id=>root.querySelector(\'#lsc-\'+id);if(cfg.standalone)root.classList.add(\'is-presentation\');const bridge=cfg.standalone||typeof google!==\'undefined\'&&google.colab&&google.colab.kernel&&typeof google.colab.kernel.invokeFunction===\'function\'&&!cfg.preview;\nconst person=$(\'person\'),vid=$(\'video\'),player=$(\'player\');let busy=false,videoURL=null,interval=null;const mode=()=>root.querySelector(\'input[name=lsc-mode]:checked\').value;const p=()=>Number(person.value);const fmt=(v,n=2)=>Number(v).toFixed(n).replace(\'.\',\',\');\nasync function call(action,args=[]){if(!bridge)throw Error(\'Ejecuta la interfaz en Google Colab.\');let d;if(cfg.standalone){const r=await fetch(\'api\',{method:\'POST\',headers:{\'Content-Type\':\'application/json\'},body:JSON.stringify({action,args}),cache:\'no-store\'});if(!r.ok)throw Error(\'Conexión con Colab: \'+r.status);d=await r.json();}else{const r=await google.colab.kernel.invokeFunction(cfg.callback+\'.\'+action,args,{});d=r&&r.data&&r.data[\'application/json\'];}if(!d)throw Error(\'Colab no devolvió datos. Verifica que la sesión siga activa.\');if(!d.ok)throw Error(d.error||\'Error de procesamiento\');return d;}\nfunction status(text){$(\'status\').textContent=text;}function lock(on){busy=on;root.querySelectorAll(\'select,input,button\').forEach(el=>{if(el.id!==\'lsc-fullscreen\')el.disabled=on||(!bridge&&[\'lsc-preview\',\'lsc-run\'].includes(el.id));});$(\'spinner\').hidden=!on;$(\'readydot\').hidden=on;if(on){const start=performance.now();$(\'elapsed\').textContent=\'0,0 s\';interval=setInterval(()=>{$(\'elapsed\').textContent=fmt((performance.now()-start)/1000,1)+\' s\';},200);}else{clearInterval(interval);$(\'elapsed\').textContent=\'\';}}\nfunction clearVideo(){player.pause();player.removeAttribute(\'src\');player.load();player.hidden=true;$(\'placeholder\').hidden=false;$(\'placeholder\').querySelector(\'strong\').textContent=\'Vista previa del vídeo\';$(\'placeholder\').querySelector(\'small\').textContent=\'Selecciona una muestra y pulsa Ver vídeo\';if(videoURL){URL.revokeObjectURL(videoURL);videoURL=null;}}\nfunction showVideo(url,local=false){clearVideo();if(local)videoURL=url;player.src=url;player.hidden=false;$(\'placeholder\').hidden=true;}\nplayer.addEventListener(\'error\',()=>{if(!player.getAttribute(\'src\'))return;player.hidden=true;$(\'placeholder\').hidden=false;$(\'placeholder\').querySelector(\'strong\').textContent=\'Vista previa no compatible\';$(\'placeholder\').querySelector(\'small\').textContent=\'El archivo todavía puede procesarse con Python.\';});\nfunction resetResult(){ $(\'word\').textContent=\'—\';$(\'score\').textContent=\'Sin analizar\';$(\'verify\').className=\'verify\';$(\'verify\').textContent=\'La etiqueta real se mostrará después de la predicción.\';[\'time\',\'infer\',\'geo\',\'vis\'].forEach(k=>$(k).textContent=\'—\');drawTop([]); }\nfunction drawTop(items){const el=$(\'top\');el.replaceChildren();for(let i=0;i<3;i++){const d=items[i];const wrap=document.createElement(\'div\');const line=document.createElement(\'div\');line.className=\'topline\';const name=document.createElement(\'span\'),value=document.createElement(\'b\');name.textContent=(i+1)+\'. \'+(d?d.sena:\'—\');value.textContent=d?fmt(d.puntuacion)+\'%\':\'—\';line.append(name,value);const track=document.createElement(\'div\');track.className=\'track\';const fill=document.createElement(\'div\');fill.className=\'fill\';fill.style.width=(d?Math.max(0,Math.min(100,d.puntuacion)):0)+\'%\';track.append(fill);wrap.append(line,track);el.append(wrap);}}\nfunction weights(w){w.forEach((v,i)=>{$(\'w\'+i).style.width=(v*100)+\'%\';$(\'wl\'+i).textContent=fmt(v*100,Math.abs(v*100-Math.round(v*100))<.01?0:1)+\'%\';});$(\'active\').textContent=\'P\'+p();}\nfunction updateList(){const old=vid.value;vid.replaceChildren();const list=cfg.samples[String(p())]||[];list.forEach(row=>{const opt=document.createElement(\'option\');opt.value=row.id;opt.textContent=$(\'labels\').checked?row.name+\' · \'+row.id:\'Muestra \'+String(row.class_id+1).padStart(2,\'0\')+\' · \'+row.id;vid.append(opt);});if(list.some(r=>r.id===old))vid.value=old;weights(cfg.weights[String(p())]);updateSource();}\nfunction updateSource(){const m=mode();$(\'source\').textContent=\'LSC50 · repetición 3\';$(\'videoid\').textContent=vid.value;$(\'modehint\').textContent=m===\'npz\'?\'La clasificación usa NPZ preextraídos; no ejecuta los extractores.\':\'Procesa el AVI original. En CPU, P0 registró 52,51 s por vídeo en promedio.\';}\nfunction changed(){clearVideo();resetResult();updateSource();status(\'Entrada configurada. Lista para analizar.\');}\nasync function previewVideo(){const d=await call(\'preview\',[p(),vid.value]);showVideo(\'data:video/mp4;base64,\'+d.video);}\nfunction showResult(d){$(\'word\').textContent=d.sena;$(\'score\').textContent=fmt(d.puntuacion)+\'% · puntuación\';drawTop(d.top3);$(\'time\').textContent=fmt(d.total_s,mode()===\'npz\'?3:2)+\' s\';$(\'infer\').textContent=fmt(d.tiempo_ms)+\' ms\';$(\'geo\').textContent=d.geometria_s==null?\'NPZ\':fmt(d.geometria_s)+\' s\';$(\'vis\').textContent=d.visual_s==null?\'NPZ\':fmt(d.visual_s)+\' s\';$(\'verify\').className=\'verify \'+(d.correcto===true?\'ok\':d.correcto===false?\'bad\':\'\');$(\'verify\').textContent=(d.correcto?\'✓ Correcto\':\'✕ Incorrecto\')+\' · Etiqueta real: \'+d.real;weights(d.pesos);}\n$(\'preview\').addEventListener(\'click\',async()=>{if(busy)return;lock(true);status(\'Preparando reproducción del vídeo…\');try{await previewVideo();status(\'Vídeo disponible.\');}catch(e){status(\'Vista previa: \'+e.message);}finally{lock(false);}});\n$(\'run\').addEventListener(\'click\',async()=>{if(busy)return;lock(true);resetResult();try{const m=mode();if(player.hidden){status(\'Preparando vista previa…\');try{await previewVideo();}catch(e){status(\'Vista previa no disponible; continuando reconocimiento.\');}}status(m===\'npz\'?\'Clasificando características preextraídas…\':\'Extrayendo MediaPipe y C-RADIOv3 y clasificando…\');const d=await call(\'recognize\',[p(),m,vid.value]);showResult(d);status(\'Reconocimiento finalizado · \'+d.sena+\' · modelos congelados.\');}catch(e){status(\'Error: \'+e.message);}finally{lock(false);}});\nperson.addEventListener(\'change\',()=>{updateList();changed();});vid.addEventListener(\'change\',changed);$(\'labels\').addEventListener(\'change\',updateList);root.querySelectorAll(\'input[name=lsc-mode]\').forEach(el=>el.addEventListener(\'change\',changed));$(\'random\').addEventListener(\'click\',()=>{if(vid.options.length){vid.selectedIndex=Math.floor(Math.random()*vid.options.length);changed();}});\nconst fullButton=$(\'fullscreen\');if(cfg.presentation_url&&!cfg.standalone){$(\'open-presentation\').href=cfg.presentation_url;$(\'open-presentation\').hidden=false;}\nfunction syncFull(){fullButton.title=document.fullscreenElement?\'Salir de pantalla completa\':(!cfg.standalone&&!document.fullscreenEnabled&&cfg.presentation_url?\'Abrir presentación en otra pestaña\':\'Pantalla completa\');fullButton.setAttribute(\'aria-label\',fullButton.title);fullButton.textContent=document.fullscreenElement?\'↙\':\'⛶\';}\nfunction openPresentation(){if(!cfg.presentation_url)return false;window.open(cfg.presentation_url,\'_blank\',\'noopener,noreferrer\');status(\'Abre la pestaña de presentación y pulsa ⛶. Si no se abrió, usa el enlace debajo de la aplicación.\');return true;}\nfullButton.addEventListener(\'click\',async()=>{if(document.fullscreenElement){await document.exitFullscreen();return;}if(!document.fullscreenEnabled&&!cfg.standalone&&openPresentation())return;try{await root.requestFullscreen();}catch(_){if(!cfg.standalone&&openPresentation())return;status(\'Pulsa F11 en la pestaña de presentación para activar la pantalla completa del navegador.\');}});\ndocument.addEventListener(\'fullscreenchange\',syncFull);syncFull();\nupdateList();resetResult();if(!bridge){$(\'previewnotice\').hidden=false;$(\'online\').textContent=\'Vista previa · sin conexión\';$(\'preview\').disabled=true;$(\'run\').disabled=true;status(\'Vista previa estática; la inferencia se habilita en Colab.\');}\n})();\n</script>\n</div>\n'

instalar_interfaz_lsc(globals())
