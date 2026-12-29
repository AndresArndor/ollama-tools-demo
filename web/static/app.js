const $ = id => document.getElementById(id);
const dialogBackStacks=new WeakMap();
function pushDialogBack(dialog,back,replace=false){
  let stack=dialogBackStacks.get(dialog);
  if(!stack){stack=[];dialogBackStacks.set(dialog,stack);}
  if(replace&&stack.length)stack[stack.length-1]=back;
  else stack.push(back);
}
function leaveDialogView(dialog){
  const stack=dialogBackStacks.get(dialog);
  if(stack?.length)stack.pop();
}
document.addEventListener('click',event=>{
  const dialog=event.target;
  if(!(dialog instanceof HTMLDialogElement)||!dialog.open)return;
  const rect=dialog.getBoundingClientRect();
  if(event.clientX>=rect.left&&event.clientX<=rect.right&&event.clientY>=rect.top&&event.clientY<=rect.bottom)return;
  const stack=dialogBackStacks.get(dialog);
  if(stack?.length)stack.pop()();
  else dialog.close();
});
document.addEventListener('close',event=>{
  if(event.target instanceof HTMLDialogElement)dialogBackStacks.delete(event.target);
},true);
const storedThinking=localStorage.getItem('ollamaLastThinking');
const defaultGenerationSettings={temperature:0,max_output_tokens:2048,max_tool_iterations:4,timeout:600,keep_alive:'15m',include_previous_thinking:false};
let storedGenerationSettings={};try{storedGenerationSettings=JSON.parse(localStorage.getItem('ollamaLastGenerationSettings')||'{}');}catch(_error){}
const state = { token: localStorage.getItem('ollamaToken') || '', lastModel: localStorage.getItem('ollamaLastModel') || '', lastThinking:storedThinking||'auto', thinkingOptions:null, chat: null, busy: false, generating: false, modelPreloading: false, preloadedModel: null, preloadedDevice: null, residentModels: [], lastContextUsage: null, contextLimit: 16384, contextDecision: null, attachments: [], capabilities: null, capabilityRequest: 0, historyMedia: [], selectingChats: false, selectedChats: new Set(), historyChats: [], deletingChats: false };
state.lastGenerationSettings={...defaultGenerationSettings,...storedGenerationSettings};
state.editing=null;
state.toolIterationsExplicit=localStorage.getItem('ollamaToolIterationsExplicit')==='true';

// Browsers and Android WebView require audio to be unlocked by a user gesture.
// Synthesizing the short chime keeps it local and avoids loading an audio asset.
const completionSound=$('completion-sound');
const soundPreference='ollamaCompletionSound';
try{completionSound.checked=localStorage.getItem(soundPreference)!=='false';}catch{ /* Default to enabled. */ }
completionSound.onchange=()=>{
  try{
    localStorage.setItem(soundPreference,String(completionSound.checked));
    $('completion-sound-status').textContent='Saved for this browser.';
  }catch{
    $('completion-sound-status').textContent='Storage unavailable. Applies until you reload.';
  }
};
window.addEventListener('storage',event=>{
  if(event.key===soundPreference||event.key===null)completionSound.checked=event.newValue!=='false';
});
$('completion-sound-test').onclick=()=>playCompletionChime(true);
let completionAudioContext=null;
function unlockCompletionAudio(){
  const AudioContext=window.AudioContext||window.webkitAudioContext;
  if(!AudioContext)return;
  try{
    if(!completionAudioContext)completionAudioContext=new AudioContext();
    if(completionAudioContext.state==='suspended')completionAudioContext.resume().catch(()=>{});
  }catch(_error){/* Completion sound is optional; chat must keep working. */}
}
function playCompletionChime(preview=false){
  if(!preview&&!completionSound.checked)return;
  const unavailable=()=>{if(preview)$('completion-sound-status').textContent='Audio unavailable in this browser.';};
  unlockCompletionAudio();
  const context=completionAudioContext;
  if(!context)return unavailable();
  const ring=()=>{
    if(context.state!=='running')return unavailable();
    const start=context.currentTime+0.015;
    const tone=(frequency,offset,duration,volume,type='sine')=>{
      const oscillator=context.createOscillator(),gain=context.createGain();
      oscillator.type=type;oscillator.frequency.setValueAtTime(frequency,start+offset);
      gain.gain.setValueAtTime(0.0001,start+offset);
      gain.gain.exponentialRampToValueAtTime(volume,start+offset+0.018);
      gain.gain.exponentialRampToValueAtTime(0.0001,start+offset+duration);
      oscillator.connect(gain);gain.connect(context.destination);
      oscillator.start(start+offset);oscillator.stop(start+offset+duration+0.02);
    };
    // A restrained rising bell: clear enough to notice, short enough not to jar.
    tone(659.25,0,0.22,0.035);
    tone(1318.5,0,0.14,0.009);
    tone(880,0.16,0.30,0.04);
    tone(1760,0.16,0.18,0.008);
  };
  if(context.state==='running')ring();else context.resume().then(ring).catch(unavailable);
}
document.addEventListener('pointerdown',unlockCompletionAudio,{passive:true});
document.addEventListener('keydown',unlockCompletionAudio,{passive:true});

$('setting-tool-iterations').addEventListener('input',()=>{
  state.toolIterationsExplicit=true;localStorage.setItem('ollamaToolIterationsExplicit','true');
});
function applyCodingRoundDefault(){
  if($('coding-mode').checked&&!$('disable-tools').checked&&!state.toolIterationsExplicit&&Number($('setting-tool-iterations').value)===4){
    $('setting-tool-iterations').value=12;
  }
}

function readGenerationSettings(){return {temperature:Number($('setting-temperature').value),max_output_tokens:Number($('setting-max-output').value),max_tool_iterations:Number($('setting-tool-iterations').value),timeout:Number($('setting-timeout').value),keep_alive:$('setting-keep-alive').value.trim(),include_previous_thinking:$('include-previous-thinking').checked};}
function showGenerationSettings(value){
  const settings={...defaultGenerationSettings,...(value||{})};
  restoreTemperature('setting-temperature',settings.temperature);
  syncGenerationTemperature();
  $('setting-max-output').value=settings.max_output_tokens;
  syncTokenLimit('setting-max-output');
  $('setting-tool-iterations').value=settings.max_tool_iterations;$('setting-timeout').value=settings.timeout;
  $('setting-keep-alive').value=settings.keep_alive;
  $('include-previous-thinking').checked=!!settings.include_previous_thinking;
}
function restoreTemperature(id,value){
  const slider=$(id);
  // Preserve values saved by API clients between the slider's usual ticks.
  slider.step=Number.isInteger(value*10)?'0.1':'any';
  slider.value=value;
}
function syncGenerationTemperature(){
  if($('setting-temperature-value'))$('setting-temperature-value').value=$('setting-temperature').value;
}
// Older cached HTML may still be served while an active generation delays activation.
if(!$('coding-mode')){
  const label=document.createElement('label');label.className='coding-mode-control';
  const input=document.createElement('input');input.id='coding-mode';input.type='checkbox';
  label.append(input,document.createTextNode(' Coding workspace'));
  document.querySelector('.attachment-toolbar').append(label);
}
if(!$('enable-router')){
  const label=document.createElement('label');label.className='coding-mode-control';
  const input=document.createElement('input');input.id='enable-router';input.type='checkbox';
  label.append(input,document.createTextNode(' Enable router'));
  document.querySelector('.attachment-toolbar').append(label);
}
if(!$('disable-tools')){
  const label=document.createElement('label');label.className='coding-mode-control';
  const input=document.createElement('input');input.id='disable-tools';input.type='checkbox';
  label.append(input,document.createTextNode(' Disable tools'));
  $('enable-router').closest('label').after(label);
}
const rawControl=document.createElement('label');rawControl.className='coding-mode-control hidden';
const rawMode=document.createElement('input');rawMode.id='raw-mode';rawMode.type='checkbox';
rawControl.append(rawMode,document.createTextNode(' Raw context'));
rawControl.title='Send chat messages without app prompts, summaries, or tools.';
const previousThinkingControl=document.createElement('label');previousThinkingControl.className='coding-mode-control';
const includePreviousThinking=document.createElement('input');includePreviousThinking.id='include-previous-thinking';includePreviousThinking.type='checkbox';
previousThinkingControl.append(includePreviousThinking,document.createTextNode(' Include previous thinking'));
previousThinkingControl.title='Replay recent completed thinking from earlier turns with this same model, within the context budget.';
const generationToggles=document.createElement('div');generationToggles.className='generation-toggles';
for(const id of ['coding-mode','enable-router','disable-tools']){
  generationToggles.append($(id).closest('label'));
}
generationToggles.append(rawControl,previousThinkingControl);
document.querySelector('.generation-settings-grid').after(generationToggles);
const remoteLabel=document.createElement('label');
remoteLabel.className='coding-mode-control hidden';
remoteLabel.innerHTML='<input type="checkbox" id="remote-mode"> Remote Agent';
generationToggles.insertBefore(remoteLabel,$('coding-mode').closest('label').nextSibling);
const remotePanel=document.createElement('div');
remotePanel.className='remote-panel hidden';
remotePanel.innerHTML=`<strong id="remote-host"></strong><span>Offline · /workspace</span>
  <button type="button" id="remote-check">Test connection</button>
  <select id="remote-snapshot" class="hidden" aria-label="Workspace snapshot"></select>
  <button class="danger hidden" type="button" id="remote-restore">Restore</button>
  <span role="status" id="remote-status"></span>`;
$('generation-settings').after(remotePanel);
$('remote-mode').onchange=()=>{
  if($('remote-mode').checked)$('coding-mode').checked=false;
  updateComposer();
};
async function remoteAdmin(operation){
  const host=state.remoteHost,snapshot=$('remote-snapshot').value;
  const restore=operation==='restore';
  if(restore&&!confirm(`Replace all workspace files on ${host} with ${$('remote-snapshot').selectedOptions[0].text}? Changes since that snapshot will be lost.`))return;
  state.remoteChecking=true;updateComposer();
  $('remote-status').textContent=restore?'Restoring…':'Checking isolation…';
  try{
    const data=await api('/api/remote/'+operation,{method:'POST',body:JSON.stringify({host,...(restore?{snapshot,approved:true}:{})})});
    $('remote-snapshot').replaceChildren(...data.snapshots.map(id=>new Option(new Date(Number(id)/1e6).toLocaleString(),id)));
    for(const id of ['remote-restore','remote-snapshot'])$(id).classList.toggle('hidden',!data.snapshots.length);
    $('remote-status').textContent=restore?'Workspace restored':'SSH and sandbox verified';
  }catch(error){$('remote-status').textContent=error.message;}
  finally{state.remoteChecking=false;updateComposer();}
}
$('remote-check').onclick=()=>remoteAdmin('check');
$('remote-restore').onclick=()=>remoteAdmin('restore');
rawMode.addEventListener('change',()=>{
  $('disable-tools').checked=rawMode.checked;
  updateComposer();
});
state.viewEpoch=0;state.streamReader=null;state.stopGeneration=null;state.historyTimer=null;
// Replace the static model name beneath the title with the chat's selector.
const modelControl=document.createElement('label');modelControl.className='model-control';
modelControl.append($('model'));
const loadModel=document.createElement('button');loadModel.id='load-model';loadModel.type='button';loadModel.textContent='Load LLM';
loadModel.title='Preload the selected model into RAM using the selected CPU/GPU mode.';
const mobileNewChat=document.createElement('button');
mobileNewChat.id='mobile-new-chat';mobileNewChat.type='button';mobileNewChat.className='primary';
mobileNewChat.textContent='+ New chat';
const modelActions=document.createElement('div');modelActions.className='chat-model-actions';
modelActions.append(loadModel,mobileNewChat);
const modelRow=document.createElement('div');modelRow.className='chat-model-row';
modelRow.append(modelControl,modelActions,$('chat-meta'));
$('chat-title').after(modelRow);
$('model').setAttribute('aria-label','Model for this chat');
$('model').title='Change the model for follow-up messages and Retry in this chat.';
const modelStatus=document.createElement('span');modelStatus.id='model-status';
modelStatus.setAttribute('role','status');modelRow.after(modelStatus);
const preloadStatus=document.createElement('span');preloadStatus.id='preload-status';
preloadStatus.setAttribute('role','status');modelStatus.after(preloadStatus);
function renderLoadModelState(){
  const selected=$('model').value;
  const phase=state.modelPreloading?'loading':state.residentModels.includes(selected)?'loaded':'unloaded';
  loadModel.classList.remove('model-load-unloaded','model-load-loading','model-load-loaded');
  loadModel.classList.add(`model-load-${phase}`);
  loadModel.setAttribute('aria-label',`${selected||'Selected model'}: ${phase}. Load LLM`);
  loadModel.title=phase==='loaded'?`${selected} is currently resident in Ollama memory.`:
    phase==='loading'?`Ollama is loading ${selected} into memory.`:
    `Preload ${selected} into RAM using the selected CPU/GPU mode.`;
}
async function refreshModelLoadStatus(){
  if(state.modelPreloading||state.modelUnloading||document.hidden)return;
  try{
    const status=await api('/api/models/preload');
    state.preloadedModel=status.model;state.preloadedDevice=status.device;
    state.residentModels=Array.isArray(status.resident_models)?status.resident_models:[];
    renderLoadModelState();
  }catch(_err){/* Keep the last known color when Ollama status cannot be checked. */}
}
setInterval(refreshModelLoadStatus,3000);
document.addEventListener('visibilitychange',()=>{if(!document.hidden)refreshModelLoadStatus();});
renderLoadModelState();

const backgroundGeneration=document.createElement('button');
backgroundGeneration.type='button';backgroundGeneration.className='background-generation hidden';
$('messages').before(backgroundGeneration);
function updateBackgroundGeneration(){
  const running=state.historyChats.filter(c=>c.generating&&c.id!==state.chat);
  backgroundGeneration.classList.toggle('hidden',!running.length&&!state.benchmarkRunning);
  if(state.benchmarkRunning){backgroundGeneration.textContent=`Benchmarking ${state.benchmarkModel||'model'} · Open dashboard`;backgroundGeneration.onclick=()=>openSystemDashboard(true);}
  else if(running.length){backgroundGeneration.textContent=`${running[0].queued?'Queued':'Generating'} in ${running[0].title||running[0].id} · Open live chat`;backgroundGeneration.onclick=()=>openChat(running[0].id);}
  clearTimeout(state.historyTimer);
  if(running.length||state.historyChats.some(c=>c.title_pending))state.historyTimer=setTimeout(()=>loadChats().catch(()=>updateBackgroundGeneration()),3000);
}


// A small code-native scene: Ararat's two peaks and a dark-green Chevrolet Niva.
const contextAnimation=document.createElement('div');
contextAnimation.className='context-animation';contextAnimation.setAttribute('aria-hidden','true');
contextAnimation.innerHTML=`
  <svg class="ararat-landscape" viewBox="0 0 640 64" preserveAspectRatio="none" focusable="false">
    <defs><linearGradient id="ararat-sky" x2="0" y2="1"><stop stop-color="#b4d0db"/><stop offset="1" stop-color="#e3e7d4"/></linearGradient></defs>
    <path fill="url(#ararat-sky)" d="M0 0h640v64H0z"/>
    <circle cx="555" cy="12" r="7" fill="#f3df9e"/>
    <path d="M66 48 146 23 194 46 265 13 307 3 343 19 398 47 445 17 505 48 576 33 640 46V64H0V49Z" fill="#91a7ad"/>
    <path d="m170 48 95-30 42-15 24 15 88 30Z" fill="#607f90"/>
    <path d="m271 16 36-13 24 15-13-5-9 8-9-8-12 7Z" fill="#f1f4ef"/>
    <path d="m378 48 67-31 61 31Z" fill="#72919b"/>
    <path d="m431 24 14-7 15 9-11-3-5 5-6-4Z" fill="#e6eeeb"/>
    <path d="M0 42q65-8 128 4t124 0 127 1 129-1 132-3v21H0Z" fill="#72916b"/>
    <path d="M0 51h640v13H0z" fill="#354441"/>
  </svg>
  <div class="niva-road-lines"></div>
  <div class="niva-car">
    <svg viewBox="0 0 130 50" role="presentation" focusable="false">
      <ellipse cx="66" cy="44" rx="56" ry="3" fill="#172b24" opacity=".25"/>
      <g class="niva-suspension">
        <rect x="5" y="20" width="9" height="19" rx="4" fill="#202725"/>
        <path d="M12 21 21 11q3-3 8-3h49q5 0 9 5l10 9 20 5q5 1 5 6v8H12Z" fill="#244c36" stroke="#173426" stroke-width="1.5"/>
        <path d="M25 11h51q5 0 9 6l6 6H17Z" fill="#3a664a"/>
        <path d="M26 12h15v11H18Z M44 12h17v11H44Z M64 12h13q4 0 7 5l5 6H64Z" fill="#bed3d3" stroke="#183b2a" stroke-width="1"/>
        <path d="M41 24v14m21-14v14m29-13v13M15 35h104" stroke="#173b29" stroke-width="1" fill="none"/>
        <path d="M48 27h6m19 0h6" stroke="#abc2aa" stroke-width="1.4"/>
        <path d="M29 5h43m-37 0v3m29-3v3" fill="none" stroke="#35463c" stroke-width="2"/>
        <rect x="113" y="27" width="8" height="5" rx="1" fill="#efdfa0"/>
        <rect x="12" y="25" width="3" height="6" rx="1" fill="#be6651"/>
        <path d="M10 38h13m78 0h23" stroke="#9ba69e" stroke-width="3"/>
        <path d="m119 33 2 1-2 1-2-1Z" fill="#d7bd6e"/>
        <text x="76" y="33" font-size="3.5" font-family="sans-serif" fill="#b8c7ae">NIVA</text>
        <g class="niva-wheel"><circle cx="33" cy="39" r="9" fill="#202725"/><circle cx="33" cy="39" r="5" fill="#abb3ab"/><path d="M33 35v8m-4-4h8" stroke="#4a5850" stroke-width="1.4"/></g>
        <g class="niva-wheel"><circle cx="100" cy="39" r="9" fill="#202725"/><circle cx="100" cy="39" r="5" fill="#abb3ab"/><path d="M100 35v8m-4-4h8" stroke="#4a5850" stroke-width="1.4"/></g>
      </g>
    </svg>
  </div>`;
$('context-meter').append(contextAnimation);
const inferenceControls=document.createElement('div');
inferenceControls.className='inference-controls';
const deviceControl=$('device').closest('label'),thinkingControl=$('think').closest('label');
deviceControl.before(inferenceControls);
for(const control of [deviceControl,thinkingControl]){
  control.classList.add('thinking-control');inferenceControls.append(control);
}
$('coding-mode').addEventListener('change',applyCodingRoundDefault);
$('coding-mode').closest('label').title='Files stay inside coding_workspace. Static sites can be checked in an isolated browser. Changes persist after Stop.';
$('enable-router').closest('label').title='Use a separate routing pass to select tools before the answer model runs.';
$('disable-tools').closest('label').title='Answer without model tools, including the router and coding workspace.';
$('disable-tools').addEventListener('change',updateComposer);
$('device').title='Auto prefers the CPU and uses qualified GPU models when the CPU is busy.';
const meterShell=document.createElement('div');meterShell.className='context-meter-shell';
const contextMeter=$('context-meter');contextMeter.replaceWith(meterShell);meterShell.append(contextMeter);
const monitorTrigger=document.createElement('button');monitorTrigger.type='button';monitorTrigger.className='system-monitor-trigger';
monitorTrigger.setAttribute('aria-label','Open live computer load dashboard');monitorTrigger.setAttribute('aria-haspopup','dialog');
monitorTrigger.setAttribute('aria-controls','system-dashboard');monitorTrigger.setAttribute('aria-expanded','false');
monitorTrigger.title='Open live computer load dashboard';meterShell.append(monitorTrigger);
const mobileComposer=matchMedia('(max-width:720px)');
const generationSettings=$('generation-settings');
const composerOptions=document.createElement('div');
composerOptions.className='composer-options';
generationSettings.before(composerOptions);
const mediaSettings=document.createElement('details');
mediaSettings.id='media-settings';
mediaSettings.className='hidden';
mediaSettings.innerHTML='<summary>Media</summary>';
mediaSettings.append(document.querySelector('.attachment-toolbar'),$('image-link-row'));
composerOptions.append(generationSettings,mediaSettings);
const mediaSummary=mediaSettings.querySelector('summary');
mediaSummary.addEventListener('click',event=>{
  event.preventDefault();
  updateMessages(()=>{
    generationSettings.open=false;
    mediaSettings.open=!mediaSettings.open;
  });
});
mediaSettings.addEventListener('toggle',updateImageLinkInput);
function updateImageLinkInput(){
  $('image-url').disabled=!mediaSettings.open||$('image-link-row').classList.contains('hidden')||$('show-image-link').disabled;
}
// An active microphone must remain visible even when both panels are closed.
const recordingControls=document.createElement('div');
recordingControls.className='recording-controls hidden';
recordingControls.append($('cancel-recording'),$('recording-status'),$('recording-time'));
composerOptions.after(recordingControls);
let audioRecording=null;

function layoutRecordingControl(){
  const mobileAudio=mobileComposer.matches&&state.capabilities?.includes('audio')===true;
  inferenceControls.parentElement.classList.toggle('mobile-audio',mobileAudio);
  const record=$('record-audio');
  const anchor=mobileAudio?inferenceControls:audioRecording?$('cancel-recording'):$('attach-video');
  if(record.nextElementSibling!==anchor)anchor.before(record);
}
function layoutComposer(){
  if(mobileComposer.matches){
    document.querySelector('.generation-settings-grid').append(deviceControl);
    $('send').after(meterShell);
    modelControl.before(loadModel);
    modelControl.after(mobileNewChat);
  }else{
    inferenceControls.prepend(deviceControl);
    $('stop').before(meterShell);
    modelActions.append(loadModel,mobileNewChat);
  }
  layoutRecordingControl();
}
mobileComposer.addEventListener('change',layoutComposer);
layoutComposer();
const systemPanel=document.createElement('section');systemPanel.id='system-dashboard';systemPanel.className='system-dashboard hidden';
systemPanel.setAttribute('role','dialog');systemPanel.setAttribute('aria-modal','false');systemPanel.setAttribute('aria-labelledby','system-heading');
systemPanel.innerHTML=`
  <div class="system-dashboard-content">
  <header class="system-heading"><div><h2 id="system-heading">Computer load</h2><span id="system-subtitle">Server computer · updates about once a second</span></div><div class="system-heading-actions"><button id="benchmark-view" type="button" aria-controls="benchmark-panel" aria-expanded="false">Benchmarks</button><button id="system-close" type="button" aria-label="Close computer load dashboard">×</button></div></header>
  <div id="system-status" class="system-status" role="status">Connecting…</div>
  <div class="system-grid">
    <section class="system-card"><h3>CPU</h3><strong id="system-cpu">Warming up…</strong><div class="system-gauge"><i id="system-cpu-fill"></i></div><div id="system-cores" class="system-cores"></div><p id="system-cpu-detail"></p><svg id="system-cpu-history" viewBox="0 0 240 36" preserveAspectRatio="none" aria-label="Recent CPU activity"><polyline fill="none" stroke="#87cbb2" stroke-width="2"/></svg></section>
    <section class="system-card"><h3>RAM used</h3><strong id="system-ram">—</strong><div class="system-gauge"><i id="system-ram-fill"></i></div><p id="system-ram-detail"></p></section>
    <section class="system-card"><h3>GPU activity</h3><strong id="system-gpu">Warming up…</strong><div class="system-gauge"><i id="system-gpu-fill"></i></div><p id="system-gpu-detail"></p></section>
    <section class="system-card"><h3>Swap used</h3><strong id="system-swap">—</strong><div class="system-gauge"><i id="system-swap-fill"></i></div><p id="system-swap-detail"></p></section>
    <section class="system-card system-token-card"><h3>Token meter</h3><strong id="system-token-rate">—</strong><div class="system-gauge token-gauge"><i id="system-token-fill"></i></div><p id="system-token-detail">No generation recorded.</p></section>
    <section class="system-card"><h3>Temperature</h3><strong id="system-temperature">—</strong><p id="system-temperature-detail"></p></section>
    <section class="system-card"><h3>App disk space</h3><strong id="system-storage">—</strong><p id="system-disk-detail"></p></section>
    <section class="system-card"><h3>Network</h3><div id="system-network"></div><p id="system-pressure"></p></section>
    <section class="system-card system-model-card"><h3>Telegram bot usage</h3>
      <strong id="system-telegram-active">—</strong> active users
      <div class="system-gauge" aria-hidden="true"><i id="system-telegram-active-fill"></i></div>
      <p><strong id="system-telegram-queue">—</strong> <span id="system-telegram-queue-label">messages are in the queue</span></p>
      <p id="system-telegram-detail"></p>
      <table class="system-telegram-table">
        <thead><tr><th scope="col">Period</th><th scope="col">Connections</th><th scope="col">Unique users</th></tr></thead>
        <tbody>
          <tr><th scope="row">All time</th><td id="telegram-connections-all_time">—</td><td id="telegram-unique-all_time">—</td></tr>
          <tr><th scope="row">This month</th><td id="telegram-connections-month">—</td><td id="telegram-unique-month">—</td></tr>
          <tr><th scope="row">This week</th><td id="telegram-connections-week">—</td><td id="telegram-unique-week">—</td></tr>
          <tr><th scope="row">Today</th><td id="telegram-connections-day">—</td><td id="telegram-unique-day">—</td></tr>
          <tr><th scope="row">This hour</th><td id="telegram-connections-hour">—</td><td id="telegram-unique-hour">—</td></tr>
        </tbody>
      </table>
    </section>
    <section class="system-card system-model-card"><h3>Ollama models</h3><div id="system-models">Connecting…</div><p id="system-requests"></p></section>
  </div>
  <section id="benchmark-panel" class="benchmark-panel hidden" aria-label="Benchmarks">
    <details id="parallel-panel">
      <summary>Parallel processing</summary>
      <p>Compare sequential CPU execution with simultaneous CPU and GPU jobs. Choose different models. Vision uses two bundled images.</p>
      <label>CPU <select id="parallel-cpu" aria-label="CPU model"></select>
        <select id="parallel-cpu-workload" aria-label="CPU workload"><option value="text">Text</option><option value="vision">Vision</option></select></label>
      <label>GPU <select id="parallel-gpu" aria-label="GPU model"></select>
        <select id="parallel-gpu-workload" aria-label="GPU workload"><option value="text">Text</option><option value="vision" selected>Vision</option></select></label>
      <button id="parallel-start" type="button" disabled>Run parallel test</button>
      <p>All three pairs must overlap, finish sooner and keep CPU time within 10% of baseline.</p>
    </details>
    <fieldset><legend>Models to test</legend><div id="benchmark-models">Loading models…</div></fieldset>
    <p>Select the models you want to test. Saved results for other models stay in the comparison. The full suite starts with CPU and GPU speed tests, followed by scored tests on CPU. <span id="benchmark-thinking-note">Thinking settings apply to scored tests.</span></p>
    <label><input id="benchmark-new-only" type="checkbox"> Run only the added question cases (skips generation speed)</label>
    <div class="benchmark-actions">
      <button id="benchmark-start" type="button" disabled>Run benchmark suite</button>
      <button id="benchmark-resume" type="button" class="hidden">Resume benchmark</button>
      <button id="benchmark-stop" type="button" class="hidden">Cancel benchmark</button>
      <button id="benchmark-download" type="button" class="hidden">Download report</button>
    </div>
    <p id="benchmark-status" role="status">Not running.</p>
    <section id="benchmark-activity" class="benchmark-activity hidden" aria-label="Benchmark progress">
      <label for="benchmark-progress" id="benchmark-progress-label">Overall progress</label>
      <progress id="benchmark-progress"></progress>
      <div id="benchmark-log" role="log" aria-label="Benchmark activity log" aria-live="off" tabindex="0"></div>
      <h3 id="benchmark-output-title">Model output</h3>
      <pre id="benchmark-output" role="log" aria-labelledby="benchmark-output-title" aria-live="off" tabindex="0"></pre>
    </section>
    <p id="benchmark-version" class="hidden"></p>
    <div id="benchmark-results"></div>
  </section>
  </div>
  ${['top-left','top-right','bottom-left','bottom-right'].map(corner=>
    `<div class="system-dashboard-resize" data-corner="${corner}" title="Resize dashboard" aria-hidden="true"></div>`
  ).join('')}`;
document.body.append(systemPanel);
const systemPanelContent=systemPanel.querySelector('.system-dashboard-content');
const desktopDashboard=matchMedia('(min-width:721px) and (pointer:fine) and (hover:hover)');
const dashboardMargin=8;
function placeSystemDashboard({left,top,width,height}){
  const availableWidth=document.documentElement.clientWidth-2*dashboardMargin;
  const availableHeight=document.documentElement.clientHeight-2*dashboardMargin;
  width=Math.min(width,availableWidth);
  height=Math.min(height,availableHeight);
  left=Math.max(dashboardMargin,Math.min(left,availableWidth+dashboardMargin-width));
  top=Math.max(dashboardMargin,Math.min(top,availableHeight+dashboardMargin-height));
  Object.assign(systemPanel.style,{
    left:`${left}px`,top:`${top}px`,width:`${width}px`,height:`${height}px`,
    right:'auto',maxHeight:'none'
  });
}
function fitSystemDashboard(){
  if(desktopDashboard.matches&&systemMonitor.open&&systemPanel.style.left){
    placeSystemDashboard(systemPanel.getBoundingClientRect());
  }
}
for(const handle of [
  systemPanel.querySelector('.system-heading'),
  ...systemPanel.querySelectorAll('.system-dashboard-resize')
]){
  const corner=handle.dataset.corner;
  let gesture;
  handle.addEventListener('pointerdown',event=>{
    if(!desktopDashboard.matches||event.pointerType!=='mouse'||event.button!==0||event.target.closest('button'))return;
    gesture={id:event.pointerId,x:event.clientX,y:event.clientY,rect:systemPanel.getBoundingClientRect()};
    handle.setPointerCapture(event.pointerId);
    event.preventDefault();
  });
  handle.addEventListener('pointermove',event=>{
    if(!desktopDashboard.matches||gesture?.id!==event.pointerId)return;
    const {left,top,right,bottom,width,height}=gesture.rect;
    const dx=event.clientX-gesture.x,dy=event.clientY-gesture.y;
    if(!corner){
      placeSystemDashboard({left:left+dx,top:top+dy,width,height});
      return;
    }
    const fromLeft=corner.endsWith('left'),fromTop=corner.startsWith('top');
    const maxWidth=(fromLeft?right:document.documentElement.clientWidth-left)-dashboardMargin;
    const maxHeight=(fromTop?bottom:document.documentElement.clientHeight-top)-dashboardMargin;
    const newWidth=Math.min(Math.max(360,width+(fromLeft?-dx:dx)),maxWidth);
    const newHeight=Math.min(Math.max(180,height+(fromTop?-dy:dy)),maxHeight);
    placeSystemDashboard({
      left:fromLeft?right-newWidth:left,
      top:fromTop?bottom-newHeight:top,
      width:newWidth,height:newHeight
    });
  });
  handle.addEventListener('lostpointercapture',()=>{gesture=null;});
}
desktopDashboard.addEventListener('change',()=>{systemPanel.removeAttribute('style');});
window.addEventListener('resize',fitSystemDashboard);
state.benchmarkRunning=false;state.benchmarkTimer=null;state.benchmarkId=null;
const systemMonitor={open:false,timer:null,controller:null,epoch:0,history:[],updated:null};
function systemText(id,text){$(id).textContent=text;}
function renderTelegramUsage(usage){
  const count=value=>Number.isInteger(value)?value.toLocaleString():'—';
  systemText('system-telegram-active',count(usage?.active_users));
  systemText('system-telegram-queue',count(usage?.queued_messages));
  systemText('system-telegram-queue-label',usage?.queued_messages===1?'message is in the queue':'messages are in the queue');
  systemGauge('system-telegram-active-fill',usage?.active_users,usage?.periods?.all_time?.unique_users??0);
  systemText('system-telegram-detail',usage
    ?`Active in the last ${usage.idle_minutes} min · A connection starts after inactivity · Server local time`
    :'Telegram usage unavailable.');
  for(const period of ['all_time','month','week','day','hour']){
    const totals=usage?.periods?.[period];
    systemText(`telegram-connections-${period}`,count(totals?.connections));
    systemText(`telegram-unique-${period}`,count(totals?.unique_users));
  }
}
function systemBytes(value){
  if(typeof value!=='number'||!Number.isFinite(value))return '—';
  if(value>=1073741824)return `${(value/1073741824).toFixed(2)} GiB`;
  if(value>=1048576)return `${(value/1048576).toFixed(1)} MiB`;
  if(value>=1024)return `${(value/1024).toFixed(1)} KiB`;
  return `${Math.round(value)} B`;
}
function systemPercent(value){return typeof value==='number'?`${value.toFixed(1)}%`:'Warming up…';}
function systemRate(value){return value==null?'warming up':`${systemBytes(value)}/s`;}
function systemGauge(id,used,total=100){
  const value=typeof used==='number'&&total>0?Math.max(0,Math.min(100,100*used/total)):0;
  $(id).style.width=`${value}%`;$(id).style.background=value>90?'#e98786':value>70?'#d7bd73':'#87cbb2';
}
function renderSystemMetrics(data){
  benchmarkView.activeRequests=(data.active_requests||0)+(data.telegram_generating?1:0)+(data.camera_generating?1:0);
  if(data.benchmark?.compact){
    updateBenchmarkControls();
    if(data.benchmark.id!==benchmarkView.job.id||data.benchmark.state!==benchmarkView.job.state)refreshBenchmark();
  }else if(data.benchmark)renderBenchmark(data.benchmark);
  else updateBenchmarkControls();
  const cpu=data.cpu||{},memory=data.memory||{},disk=data.disk_space||{};
  systemText('system-cpu',systemPercent(cpu.busy_percent));systemGauge('system-cpu-fill',cpu.busy_percent);
  $('system-cores').replaceChildren();
  for(const core of cpu.cores||[]){const bar=document.createElement('span');bar.title=`${core.name}: ${systemPercent(core.busy_percent)}`;const fill=document.createElement('i');fill.style.height=`${core.busy_percent||0}%`;bar.append(fill);$('system-cores').append(bar);}
  const load=cpu.load_average?.map(value=>value.toFixed(2)).join(' / ')||'unavailable';
  systemText('system-cpu-detail',`${cpu.logical_cpus||'?'} logical CPUs · ${cpu.frequency_mhz?`${(cpu.frequency_mhz/1000).toFixed(2)} GHz avg`:'frequency unavailable'}\nLoad 1/5/15 min: ${load} · I/O wait ${systemPercent(cpu.iowait_percent)}`);
  if(typeof cpu.busy_percent==='number'){
    systemMonitor.history.push(cpu.busy_percent);systemMonitor.history=systemMonitor.history.slice(-60);
    $('system-cpu-history').querySelector('polyline').setAttribute('points',systemMonitor.history.map((value,index)=>`${index*240/Math.max(1,systemMonitor.history.length-1)},${34-value*.32}`).join(' '));
  }
  systemText('system-ram',`${systemBytes(memory.used_bytes)} / ${systemBytes(memory.total_bytes)}`);
  systemGauge('system-ram-fill',memory.used_bytes,memory.total_bytes);
  systemText('system-ram-detail',`Available ${systemBytes(memory.available_bytes)}\nCached ${systemBytes(memory.cached_bytes)}`);
  systemText('system-swap',memory.swap_total_bytes===0?'Not configured':`${systemBytes(memory.swap_used_bytes)} / ${systemBytes(memory.swap_total_bytes)}`);
  systemGauge('system-swap-fill',memory.swap_used_bytes,memory.swap_total_bytes);
  systemText('system-swap-detail',`Swap in ${systemRate(data.swap_io?.pswpin)}\nSwap out ${systemRate(data.swap_io?.pswpout)}`);
  const meters=data.token_meters||[],token=meters.find(item=>item.chat_id===state.chat)||meters.find(item=>item.active)||meters[0];
  if(!token){
    systemText('system-token-rate','Idle');systemText('system-token-detail','No generation recorded.');systemGauge('system-token-fill',0);
  }else{
    const rate=typeof token.tokens_per_second==='number'?`${token.tokens_per_second.toFixed(2)} tok/s`:(token.active?'Waiting…':'Rate unavailable');
    const approximate=token.output_tokens_estimated?'~':'';
    const usage=token.context_usage||{},used=usage.used_tokens,limit=usage.context_tokens;
    systemText('system-token-rate',rate);
    systemText('system-token-detail',`${token.active?(token.phase==='queued'?'Queued':token.phase==='processing_prompt'?'Processing prompt':'Generating'):'Last generation'} · ${token.model||'model'}\n${approximate}${token.output_tokens||0} output tokens${token.prompt_tokens!=null?` · ${token.prompt_tokens} prompt tokens`:''} · ${token.elapsed_seconds.toFixed(1)}s${used!=null&&limit?`\nContext ${Number(used).toLocaleString()} / ${Number(limit).toLocaleString()} tokens`:''}`);
    systemGauge('system-token-fill',used??0,limit||1);
  }
  const sensors=data.temperatures||[],hot=sensors.length?Math.max(...sensors.map(sensor=>sensor.celsius)):null;
  systemText('system-temperature',hot==null?'Unavailable':`${hot.toFixed(1)} °C`);
  systemText('system-temperature-detail',sensors.length?sensors.map(sensor=>`${sensor.name}: ${sensor.celsius.toFixed(1)} °C`).join(' · '):'Temperature sensors are not exposed by this system.');
  const gpus=data.gpus||[],known=gpus.filter(g=>typeof g.busy_percent==='number');
  const gpuPeak=known.length?Math.max(...known.map(g=>g.busy_percent)):null;
  systemText('system-gpu',gpuPeak==null?(gpus.some(g=>String(g.source||'').includes('RC6'))?'Warming up…':'Unavailable'):`${known.some(g=>g.estimated)?'≈ ':''}${gpuPeak.toFixed(1)}%`);
  systemGauge('system-gpu-fill',gpuPeak);
  systemText('system-gpu-detail',gpus.length?gpus.map(g=>`${g.name}\n${g.frequency_mhz!=null?g.frequency_mhz+' MHz · ':''}${g.integrated===true?'Shared system RAM':g.integrated===false?'Discrete GPU':'Memory type unknown'}\n${g.source}${g.estimated&&g.source!=='unavailable'?' · activity estimate, includes desktop/display work':''}${g.vram_total_bytes!=null?'\nVRAM '+systemBytes(g.vram_used_bytes)+' / '+systemBytes(g.vram_total_bytes):''}`).join('\n\n'):'No readable GPU telemetry.');
  systemText('system-storage',disk.free_bytes==null?'Unavailable':`${systemBytes(disk.free_bytes)} free`);
  systemText('system-disk-detail',(data.disks||[]).map(item=>`${item.name}: read ${systemRate(item.read_bytes_per_second)}, write ${systemRate(item.write_bytes_per_second)}`).join('\n')||'Disk I/O unavailable');
  $('system-network').replaceChildren();
  for(const item of (data.network||[]).slice(0,6)){const line=document.createElement('p');line.textContent=`${item.name}: ↓ ${systemRate(item.receive_bytes_per_second)} · ↑ ${systemRate(item.send_bytes_per_second)}`;$('system-network').append(line);}
  if(!data.network?.length)systemText('system-network','Network counters unavailable');
  const pressure=data.pressure||{};
  systemText('system-pressure',`10s stalls — CPU ${pressure.cpu??'—'}%, RAM ${pressure.memory??'—'}%, I/O ${pressure.io??'—'}%`);
  $('system-models').replaceChildren();
  if(!data.ollama?.available)systemText('system-models',data.ollama?.error||'Model telemetry unavailable');
  else if(!data.ollama.models.length)systemText('system-models','No model loaded, or a model is still loading.');
  else for(const model of data.ollama.models){
    const row=document.createElement('div');row.className='system-model';
    const name=document.createElement('b');name.textContent=model.name;row.append(name);
    const detail=document.createElement('p');
    detail.textContent=`Reported allocation ${systemBytes(model.memory_bytes)} · VRAM ${systemBytes(model.vram_bytes)} · Context ${model.context_tokens?.toLocaleString()||'—'}${model.quantization?' · '+model.quantization:''}`;
    row.append(detail);$('system-models').append(row);
  }
  systemText('system-requests',(data.processors?processorSummary(data.processors).join(' · ')+'\n':'')+`Active requests ${data.active_requests??'—'} · Waiting for context ${data.waiting_for_context??'—'} · Model allocation is not GPU utilization.`);
  renderTelegramUsage(data.telegram_usage);
  systemMonitor.updated=data.timestamp;
  systemText('system-status',`Live · updated ${new Date(data.timestamp).toLocaleTimeString()}${cpu.busy_percent==null?' · CPU rate needs a second sample':''}`);
  systemPanel.classList.remove('stale');
}
const benchmarkView={open:false,models:[],choices:new Map(),thinkingChoices:new Map(),version:null,job:{state:'idle'},
  activeRequests:0,starting:false,loading:false,graphKey:null,cases:{},activity:null,
  outputJob:null,outputFollow:true};
const benchmarkGraphs=[
  ['speed','Generation speed','tokens/s'],
  ['reasoning','Reasoning precision','%'],
  ['logic','Logic','%'],
  ['philosophy_of_science','Philosophy of science','%'],
  ['coding','Coding','%'],
  ['fact_checking','Fact-checking with sources','%'],
  ['self_correction','Self-correction','%'],
  ['agentic','Fixture tool tasks','%'],
  ['image','Image recognition','%'],
  ['audio','Voice recognition','%'],
];
const benchmarkCapabilities={agentic:'tools',image:'vision',audio:'audio'};
function chosenBenchmarkModels(){
  return benchmarkView.models.filter(model=>benchmarkView.choices.get(model.name)).map(model=>model.name);
}
function populateParallelModels(models){
  for(const device of ['cpu','gpu']){
    const select=$('parallel-'+device),workload=$('parallel-'+device+'-workload');
    const saved=select.value;
    const names=models.filter(m=>m.capabilities?.includes('completion')).map(m=>m.name);
    select.replaceChildren(...names.map(name=>new Option(name,name)));
    const preferred=device==='cpu'?'gpt-oss:20b':'qwen3.5:0.8b';
    select.value=names.includes(saved)?saved:names.includes(preferred)?preferred:names[device==='cpu'?0:1]||'';
    select.onchange=()=>{
      const vision=models.find(m=>m.name===select.value)?.capabilities?.includes('vision');
      workload.options[1].disabled=!vision;
      if(!vision)workload.value='text';
      updateBenchmarkControls();
    };
    select.onchange();
  }
}
$('parallel-start').onclick=async()=>{
  if(benchmarkView.starting||state.benchmarkRunning)return;
  benchmarkView.starting=true;updateBenchmarkControls();
  const body={parallel:true,cpu_model:$('parallel-cpu').value,gpu_model:$('parallel-gpu').value,
    cpu_workload:$('parallel-cpu-workload').value,gpu_workload:$('parallel-gpu-workload').value};
  try{renderBenchmark(await api('/api/benchmarks',{method:'POST',body:JSON.stringify(body)}));}
  catch(err){systemText('benchmark-status',err.message);}
  finally{benchmarkView.starting=false;updateBenchmarkControls();}
};
function parallelReport(job){
  const c=job.configuration,result=job.report?.parallel_result;
  const lines=['CPU · '+c.cpu_model+' ('+c.cpu_workload+')','GPU · '+c.gpu_model+' ('+c.gpu_workload+')'];
  if(result)lines.push((result.passed?'Passed':result.verified?'Keep queued':'Inconclusive')+' · '+parallelOutcome(result));
  for(const leg of job.report?.samples||job.samples||[]){
    const timing=sample=>sample.wall_seconds.toFixed(2)+'s at '+sample.generation_tokens_per_second.toFixed(2)+' tok/s';
    lines.push('Trial '+leg.trial+(leg.cold?' · Cold':' · Warm')+(leg.parallel?' · Parallel':' · Sequential')+
      ' · '+leg.seconds.toFixed(2)+'s total\nFirst '+timing(leg.first)+' · Second '+timing(leg.second)+
      (leg.parallel?' · '+leg.overlap_seconds.toFixed(2)+'s overlap':''));
  }
  return lines.join('\n\n');
}
function updateBenchmarkControls(){
  $('parallel-start').disabled=state.benchmarkRunning||benchmarkView.starting||state.busy||
    benchmarkView.activeRequests>0||!$('parallel-cpu').value||!$('parallel-gpu').value||
    $('parallel-cpu').value===$('parallel-gpu').value;
  $('benchmark-start').disabled=state.benchmarkRunning||benchmarkView.starting||state.busy||
    benchmarkView.activeRequests>0||!chosenBenchmarkModels().length;
  $('benchmark-results').querySelectorAll('button[data-category]').forEach(button=>{
    button.disabled=$('benchmark-start').disabled;
  });
  $('benchmark-new-only').disabled=state.benchmarkRunning||benchmarkView.starting;
  $('benchmark-stop').classList.toggle('hidden',!state.benchmarkRunning);
  const job=benchmarkView.job,resume=$('benchmark-resume');
  const canResume=['interrupted','cancelled','failed'].includes(job.state)&&
    !!job.configuration?.models&&!!benchmarkView.version&&job.report?.suite_version===benchmarkView.version;
  resume.classList.toggle('hidden',!canResume);
  resume.disabled=benchmarkView.starting||state.busy||benchmarkView.activeRequests>0;
  $('benchmark-download').classList.toggle('hidden',!benchmarkView.job.report);
  $('benchmark-models').querySelectorAll('input, select').forEach(control=>{
    control.disabled=state.benchmarkRunning||benchmarkView.starting||
      (control.tagName==='SELECT'&&!benchmarkView.choices.get(control.dataset.model));
  });
}
async function loadBenchmarkModels(){
  if(benchmarkView.loading)return;
  benchmarkView.loading=true;
  try{
    const {models,parallel_models,unsupported_models=[],version,cases,quality_output_tokens}=await api('/api/benchmarks/models');
    const thinkingNote=Number.isFinite(quality_output_tokens)
      ?'Thinking counts toward the '+quality_output_tokens.toLocaleString()+'-token limit per scored call.'
      :'Thinking settings apply to scored tests.';
    systemText('benchmark-thinking-note',thinkingNote);
    populateParallelModels(parallel_models||models);
    benchmarkView.models=models;benchmarkView.version=version;benchmarkView.cases=cases||{};
    benchmarkView.graphKey=null;
    $('benchmark-models').replaceChildren(...models.map(model=>{
      if(!benchmarkView.choices.has(model.name))benchmarkView.choices.set(model.name,true);
      const item=document.createElement('div');item.className='benchmark-model-choice';
      const label=document.createElement('label'),input=document.createElement('input');
      input.type='checkbox';input.checked=benchmarkView.choices.get(model.name);
      input.onchange=()=>{benchmarkView.choices.set(model.name,input.checked);updateBenchmarkControls();};
      label.append(input,document.createTextNode(model.name));item.append(label);
      if(model.thinking?.values?.length){
        const thinking=document.createElement('select');
        thinking.dataset.model=model.name;
        thinking.setAttribute('aria-label',model.name+' quality thinking');
        thinking.title=thinkingNote;
        const values=model.thinking.values;
        const preferred=benchmarkView.thinkingChoices.get(model.name)||
          benchmarkView.job.configuration?.thinking?.[model.name]||'benchmark-default';
        showThinkingOptions(thinking,model.thinking,preferred);
        const minimum=values.includes('off')?'off':values[0];
        thinking.prepend(new Option('Benchmark default ('+minimum+')','benchmark-default'));
        if(!['auto',...values].includes(preferred))thinking.value='benchmark-default';
        benchmarkView.thinkingChoices.set(model.name,thinking.value);
        thinking.onchange=()=>benchmarkView.thinkingChoices.set(model.name,thinking.value);
        const thinkingLabel=document.createElement('label');
        thinkingLabel.append(document.createTextNode('Thinking'),thinking);item.append(thinkingLabel);
      }else benchmarkView.thinkingChoices.delete(model.name);
      return item;
    }));
    if(!models.length)systemText('benchmark-models','No eligible installed models.');
    for(const model of unsupported_models){
      const note=document.createElement('small');
      note.textContent=model.name+' · '+(model.capabilities.includes('embedding')
        ?'Embeddings only. These tests require text generation.':'Text generation unavailable.');
      $('benchmark-models').append(note);
    }
    renderBenchmarkActivity(benchmarkView.job);
    renderBenchmarkGraphs();
  }catch(err){systemText('benchmark-models',err.message);}
  finally{benchmarkView.loading=false;updateBenchmarkControls();}
}
function benchmarkComparison(job){
  if(job.report?.comparisons)return job.report.comparisons;
  if(job.comparisons)return job.comparisons;
  const model=job.configuration?.model, summary=job.report?.summary;
  return model&&summary?{[model]:{speed:{status:job.state,summary,samples:job.report.samples,
                                      warmups:job.report.warmups,notes:job.report.notes}}}:{};
}
function recordedBenchmarkOutput(job){
  const config=job.configuration||{},comparisons=benchmarkComparison(job);
  const responses=[];
  for(const model of config.models||[]){
    for(const [category] of benchmarkGraphs){
      if(config.category&&category!==config.category)continue;
      for(const test of (comparisons[model]?.[category]?.cases||[]).slice(-8)){
        const answer=test.recorded_output??test.answer;
        const text=answer==null
          ?`No response recorded${test.error_detail||test.error?` (${test.error_detail||test.error})`:''}.`
          :typeof answer==='string'?answer:JSON.stringify(answer);
        responses.push(`${model} · ${category} · ${test.id}\n${text}`);
      }
    }
  }
  return responses.slice(-8).join('\n\n');
}
function renderBenchmarkOutput(job){
  const pane=$('benchmark-output');
  const fresh=benchmarkView.outputJob!==job.id;
  benchmarkView.outputJob=job.id;
  if(fresh)benchmarkView.outputFollow=true;
  else if(pane.clientHeight)benchmarkView.outputFollow=followsLatest(pane);
  let title='Model output',text=job.model_output?.trimStart();
  if(job.model_output===undefined){
    text=recordedBenchmarkOutput(job);
    if(text)title='Recorded model responses';
  }
  if(job.configuration?.parallel){
    title='Parallel performance';text=parallelReport(job);
  }
  if(!text)text=job.state==='running'?'Waiting for model output…':'No model output was recorded.';
  systemText('benchmark-output-title',title);
  const previous=pane.textContent;
  if(text!==previous){
    const position=pane.scrollTop;
    if(!fresh&&previous&&text.startsWith(previous)&&pane.firstChild)
      pane.firstChild.appendData(text.slice(previous.length));
    else if(fresh||benchmarkView.outputFollow)
      pane.textContent=text;
    if(!benchmarkView.outputFollow)pane.scrollTop=position;
  }
  if(benchmarkView.outputFollow)pane.scrollTop=pane.scrollHeight;
}
$('benchmark-output').addEventListener('scroll',event=>{
  const pane=event.currentTarget;
  if(!pane.clientHeight)return;
  const wasFollowing=benchmarkView.outputFollow;
  benchmarkView.outputFollow=followsLatest(pane);
  if(!wasFollowing&&benchmarkView.outputFollow)renderBenchmarkOutput(benchmarkView.job);
});
function renderBenchmarkActivity(job){
  $('benchmark-activity').classList.toggle('hidden',!job.id);
  if(!job.id)return;
  const log=$('benchmark-log'),progress=$('benchmark-progress');
  const first=benchmarkView.activity?.id!==job.id;
  if(first){
    benchmarkView.activity={id:job.id,phase:null,counts:new Map()};
    log.replaceChildren();
  }
  const activity=benchmarkView.activity,config=job.configuration||{};
  const comparisons=benchmarkComparison(job);
  const models=config.models||(config.model?[config.model]:[]);
  const savedCategories=job.state==='complete'&&job.report?.suite_version
    ?new Set(models.flatMap(model=>Object.keys(comparisons[model]||{}))):null;
  const categories=config.category?[config.category]:config.model?['speed']:
    benchmarkGraphs.map(([key])=>key).filter(key=>{
      if(key==='speed'&&config.new_only)return false;
      return savedCategories?savedCategories.has(key):
        key==='speed'||Object.hasOwn(benchmarkView.cases,key);
    });
  const entries=[];
  let done=0,fraction=0,total=models.length*categories.length,currentCases='';
  for(const model of models){
    for(const category of categories){
      const result=comparisons[model]?.[category];
      if(!result||result.status==='skipped')continue;
      if(['complete','failed','unsupported','unavailable'].includes(result.status)&&
         !(config.model&&job.state!=='complete'))done++;
      const cases=result.cases||[];
      const count=Object.keys(benchmarkView.cases[category]||{}).length;
      if(result.status==='partial'&&cases.length){
        const fullCount=!config.new_only&&count;
        if(fullCount)fraction+=Math.min(cases.length/count,1);
        currentCases=fullCount?`${cases.length}/${count} cases recorded`:
          `${cases.length} cases recorded`;
      }
      const key=JSON.stringify([model,category]);
      const seen=activity.counts.get(key)??(first?Math.max(0,cases.length-8):0);
      for(const test of cases.slice(seen)){
        const outcome=test.error_code|| (test.error?'request error':
          typeof test.correct==='boolean'?(test.correct?'pass':'miss'):
            Number.isInteger(test.word_errors)?test.word_errors+' word errors':'recorded');
        entries.push(`${model} · ${category} · ${test.id} · ${outcome.replaceAll('_',' ')}`);
      }
      activity.counts.set(key,Math.max(seen,cases.length));
    }
  }
  let unit='sections';
  if(config.model||config.parallel){
    unit='measurements';
    total=2*(config.repeats||0);
    done=(job.report?.samples||job.samples||[]).length;
  }
  const last=job.message||job.state;
  if(last!==activity.phase){
    activity.phase=last;
    entries.push(last);
  }
  const known=total>0&&(config.parallel||config.category||config.model||savedCategories||Object.keys(benchmarkView.cases).length);
  if(known){
    progress.max=total;
    progress.value=Math.min(total,done+fraction);
    const label=`${done}/${total} ${unit} processed`;
    systemText('benchmark-progress-label',[label,currentCases].filter(Boolean).join(' · '));
  }else{
    progress.removeAttribute('value');
    systemText('benchmark-progress-label','Overall progress');
  }
  if(!entries.length)return;
  const follow=log.scrollHeight-log.scrollTop-log.clientHeight<24;
  const stamp=new Date().toLocaleTimeString();
  for(const entry of (first?entries.slice(-9):entries)){
    const line=document.createElement('div');
    line.textContent=`[${stamp}] ${entry}`;
    log.append(line);
  }
  while(log.childElementCount>160)log.firstElementChild.remove();
  if(follow)log.scrollTop=log.scrollHeight;
}
function benchmarkBar(label,value,scale,unit,mode,details,key){
  const row=document.createElement('div');row.className='benchmark-bar-row';
  const name=document.createElement('span');name.textContent=label;
  const gauge=document.createElement('span');gauge.className='benchmark-bar';
  if(Number.isFinite(value)){
    const fill=document.createElement('i');fill.className=mode||'score';
    fill.style.width=`${Math.min(100,100*value/scale)}%`;gauge.append(fill);
  }
  const metric=document.createElement('span');
  metric.textContent=Number.isFinite(value)?`${value.toFixed(unit==='%'?0:2)} ${unit}`:'Unavailable';
  appendBenchmarkCounts(metric,details,key);
  row.append(name,gauge,metric);return row;
}
function appendBenchmarkCounts(target,details,key){
  const cases=details?.cases||[];
  const errors=cases.filter(test=>test.error).length;
  let count;
  if(key==='audio'&&cases.length){
    const exact=cases.filter(test=>!test.error&&test.word_errors===0).length;
    count=exact+'/'+cases.length+' exact clips';
  }else if(Number.isInteger(details?.passed)&&Number.isInteger(details?.total)){
    count=details.passed+'/'+details.total+' passed';
  }else if(cases.length&&errors===cases.length){
    count='0/'+cases.length+' passed';
  }
  for(const label of [count,errors?errors+' request '+(errors===1?'error':'errors'):null]){
    if(!label)continue;
    const line=document.createElement('small');line.className='benchmark-passed-count';
    line.textContent=label;
    target.append(line);
  }
}
function benchmarkCaseField(target,label,value){
  if(value===undefined||value===null||value==='')return;
  const term=document.createElement('dt'),body=document.createElement('dd');
  term.textContent=label;
  body.textContent=typeof value==='object'?Object.entries(value).map(([key,text])=>key+': '+text).join('\n'):String(value);
  target.append(term,body);
}
function benchmarkCaseWhy(test,definition){
  if(test.error){
    return [test.error_detail||'The request ended before an answer could be graded.', 'Recorded error: '+test.error+'.'];
  }
  if(Number.isInteger(test.word_errors)){
    return [test.word_errors===0?'The transcript matched every reference word.':
      test.word_errors+' word edits were needed to match '+test.reference_words+' reference words.'];
  }
  if(test.correct)return [test.format_valid===false
    ?'The answer and required checks passed. The response format failed.'
    :'The response passed every required check.'];
  const reasons=[];
  if(test.reason==='tool_round_limit')reasons.push('The model reached the tool-call limit without completing the task.');
  if(test.answer===null&&!test.reason)reasons.push(test.recorded_output
    ?'The response could not be read in the required answer format.':'No usable final answer was recorded.');
  for(const [key,passed] of Object.entries(test.checks||{})){
    if(passed)continue;
    if(key==='evidence'){
      const sourceIds=value=>String(value??'').replace(/[\[\]]/g,'').split(',').map(value=>value.trim().toLowerCase()).sort().join(',');
      const actual=test.answer?.evidence,expected=(test.expected||definition.expected)?.evidence;
      reasons.push(actual&&expected&&sourceIds(actual)===sourceIds(expected)
        ?'The source IDs match, but the citation format failed the exact check.'
        :'The supporting source IDs did not match the required set.');
    }else if(key==='verdict')reasons.push('The verdict did not match what the supplied records establish.');
    else if(key==='decision')reasons.push('The model made the wrong choice about keeping or revising the earlier answer.');
    else if(key==='answer'&&test.answer!==null)reasons.push('The answer field did not match the expected value exactly.');
    else if(key==='tool calls')reasons.push('The recorded tool calls did not match the required calls.');
    else if(key==='tool order')reasons.push('The dependent tool calls did not happen in the required rounds.');
  }
  if(Array.isArray(test.tool_trace)&&Array.isArray(definition.required_tools)&&!test.checks){
    const actual=[...test.tool_trace].sort(),required=[...definition.required_tools].sort();
    if(JSON.stringify(actual)!==JSON.stringify(required))reasons.push('The recorded tool calls did not match the required calls.');
    else if(!reasons.length&&definition.dependencies?.length)
      reasons.push('The saved trace does not show the separate rounds needed to verify tool order.');
  }
  if(test.format_valid===false&&test.answer!==null)
    reasons.push('The response did not meet the required answer format.');
  if(!reasons.length)reasons.push(definition.task==='write'
    ?'The snippet did not match any accepted reference form.'
    :'The recorded answer did not match the reference answer.');
  return reasons;
}
function benchmarkFixturePreview(box,target,filename){
  if(!/^[a-z0-9-]+\.(png|wav)$/.test(filename||''))return;
  const preview=document.createElement('div');preview.className='benchmark-fixture-preview';
  target.append(preview);
  async function load(){
    if(!box.open)return;
    box.removeEventListener('toggle',load);
    try{
      const response=await fetch('/api/benchmarks/fixtures/'+encodeURIComponent(filename),{headers:authHeaders()});
      if(!response.ok)throw new Error('Fixture unavailable.');
      const reader=new FileReader();
      reader.onload=()=>{
        const audio=filename.endsWith('.wav'),media=document.createElement(audio?'audio':'img');
        if(audio)media.controls=true;
        else media.alt='Benchmark image for '+filename;
        media.src=reader.result;preview.replaceChildren(media);
      };
      reader.onerror=()=>{preview.textContent='Fixture preview unavailable.';};
      reader.readAsDataURL(await response.blob());
    }catch{preview.textContent='Fixture preview unavailable.';}
  }
  box.addEventListener('toggle',load);
}
function benchmarkCase(test,key){
  const definition=test.definition||benchmarkView.cases[key]?.[test.id]||{};
  const box=document.createElement('details');box.className='benchmark-case';
  const title=document.createElement('summary');
  const outcome=test.error_code==='token_limit'?'Output limit':test.error_code==='timeout'?'Request timeout':
    test.error?'Request error':test.format_valid===false
      ?(test.correct?'Pass · format miss':'Miss · format miss'):
      typeof test.correct==='boolean'?(test.correct?'Pass':'Miss'):
    test.word_errors===0?'Exact transcript':Number.isInteger(test.word_errors)?test.word_errors+' word errors':'No result';
  const name=String(test.id).replaceAll('-',' ');
  title.textContent=name.charAt(0).toUpperCase()+name.slice(1)+' · '+outcome;
  const columns=document.createElement('div');columns.className='benchmark-case-columns';
  const prompt=document.createElement('dl'),result=document.createElement('dl');
  benchmarkCaseField(prompt,'Language',definition.language);
  if(definition.task==='read'||definition.task==='write')
    benchmarkCaseField(prompt,'Task',definition.task==='read'?'Read code':'Write code');
  benchmarkCaseField(prompt,'Test',definition.prompt||'The description was not saved for this case.');
  benchmarkCaseField(prompt,'Fixture',definition.fixture);
  benchmarkCaseField(prompt,'Previous answer',definition.previous_answer);
  benchmarkCaseField(prompt,'Feedback',definition.feedback);
  if(key==='coding'&&Array.isArray(definition.expected))
    benchmarkCaseField(prompt,'Accepted answers',definition.expected.join('\n'));
  else benchmarkCaseField(prompt,'Expected result',test.expected??definition.expected);
  if(Array.isArray(definition.required_tools)){
    benchmarkCaseField(prompt,'Required tool calls',definition.required_tools.join(', ')||'None');
    benchmarkCaseField(prompt,'Required dependency order',definition.dependencies?.map(pair=>pair.join(' → ')).join(', '));
  }
  benchmarkCaseField(result,'Recorded answer',test.answer);
  benchmarkCaseField(result,'Answer field used',test.answer_field);
  benchmarkCaseField(result,'Native final response',test.native_answer);
  benchmarkCaseField(result,'Recorded output',test.recorded_output);
  benchmarkCaseField(result,'Formatted output',test.formatted_output);
  benchmarkCaseField(result,'Extracted value',test.formatted_answer);
  benchmarkCaseField(result,'Formatting error',test.formatting_error);
  if(Array.isArray(test.tool_trace))benchmarkCaseField(result,'Tool calls made',test.tool_trace.join(' → ')||'None');
  benchmarkCaseField(result,'Recoverable text tool call',test.recoverable_text_tool_call);
  benchmarkCaseField(result,'Why it scored this way',benchmarkCaseWhy(test,definition).join('\n'));
  if(Array.isArray(test.calls)){
    const metrics=[['load_seconds','load'],['first_event_seconds','first stream event'],
      ['first_answer_seconds','first answer text'],['wall_seconds','total']];
    const calls=test.calls.map((call,index)=>'Call '+(index+1)+' · '+metrics
      .filter(([field])=>Number.isFinite(call[field]))
      .map(([field,label])=>label+' '+call[field].toFixed(2)+' s').join(' · '));
    benchmarkCaseField(result,'Timing',calls.join('\n'));
  }
  const testColumn=document.createElement('div');testColumn.append(prompt);
  benchmarkFixturePreview(box,testColumn,definition.fixture);
  columns.append(testColumn,result);box.append(title,columns);
  return box;
}
function benchmarkDetails(details,unit,key){
  const box=document.createElement('details'),title=document.createElement('summary');title.textContent='Details';box.append(title);
  if(unit==='tokens/s'){
    for(const mode of ['cpu','gpu']){
      const summary=details.summary?.[mode],line=document.createElement('p');
      const fmt=(n,digits=2)=>Number.isFinite(n)?n.toFixed(digits):'—';
      line.textContent=`${mode.toUpperCase()} · ${summary?.runs||0} measured trials · prompt ${fmt(summary?.prompt_tokens_per_second)} tokens/s · first token ${fmt(summary?.first_token_seconds)} s · total ${fmt(summary?.wall_seconds)} s`;
      const measured=(details.samples||[]).filter(sample=>sample.mode===mode&&sample.verified);
      const placement=measured.at(-1)?.placement;
      if(Number.isFinite(placement?.gpu_allocation_fraction))
        line.textContent+=` · ${(placement.gpu_allocation_fraction*100).toFixed(0)}% GPU allocation`;
      if(details.errors?.[mode])line.textContent+=` · ${details.errors[mode]}`;
      box.append(line);
    }
    if(Number.isFinite(details.summary?.gpu_speedup)){
      const line=document.createElement('p');line.textContent=`GPU / CPU: ${details.summary.gpu_speedup.toFixed(2)}×`;box.append(line);
    }
    const exclusions=new Set((details.samples||[]).map(sample=>sample.excluded_reason).filter(Boolean));
    for(const reason of exclusions){
      const line=document.createElement('p');line.textContent=reason;box.append(line);
    }
  }else{
    const labels={'answer':'Answer accuracy','decision':'Keep/revise accuracy','tool calls':'Required tool calls',
      'tool order':'Tool-call order','verdict':'Verdict accuracy','evidence':'Source accuracy',
      'format':'Format compliance','strict':'All checks including format'};
    for(const [check,counts] of Object.entries(details.by_check||{})){
      const line=document.createElement('p');
      line.textContent=labels[check]+': '+counts.passed+'/'+counts.total+
        ' ('+(100*counts.passed/counts.total).toFixed(1)+'%)';
      box.append(line);
    }
    for(const [task,label] of [['read','Read code'],['write','Write code']]){
      const counts=details.by_task?.[task];
      if(!counts)continue;
      const line=document.createElement('p');line.textContent=`${label}: ${counts.passed}/${counts.total}`;box.append(line);
    }
    if(Number.isFinite(details.word_error_rate)){
      const line=document.createElement('p');line.textContent=`Word error rate: ${(details.word_error_rate*100).toFixed(1)}%`;box.append(line);
    }
    for(const test of details.cases||[])box.append(benchmarkCase(test,key));
  }
  return box;
}
function benchmarkRank(details,key){
  if(key!=='speed')return Number.isFinite(details?.score)?details.score:-Infinity;
  const rates=['cpu','gpu'].map(mode=>details?.summary?.[mode]?.generation_tokens_per_second);
  return Math.max(-Infinity,...rates.filter(Number.isFinite));
}
function renderBenchmarkGraphs(){
  if(!benchmarkView.open)return;
  const job=benchmarkView.job,current=benchmarkComparison(job);
  const comparisons={...current};
  const previous=job.previous_results||{};
  for(const [model,rows] of Object.entries(previous)){
    comparisons[model]={...comparisons[model]};
    for(const [key,source] of Object.entries(rows)){
      if(!comparisons[model][key]||comparisons[model][key].status==='skipped'){
        comparisons[model][key]={...source.result,previousSource:source};
      }
    }
  }
  const reportVersion=job.report?.suite_version, availableVersion=benchmarkView.version;
  const versionLabel=$('benchmark-version');
  versionLabel.textContent=reportVersion&&availableVersion&&reportVersion!==availableVersion
    ?'Showing '+reportVersion+' results. The '+availableVersion+' suite is ready to run.'
    :reportVersion?'Suite '+reportVersion+(job.report?.mixed_coverage?' · Mixed case coverage':
      job.configuration?.new_only?' · New cases only':''):'';
  if(job.configuration?.tool_assistance){
    versionLabel.textContent=[versionLabel.textContent,'Tool assistance'].filter(Boolean).join(' · ');
  }
  versionLabel.classList.toggle('hidden',!versionLabel.textContent);
  const names=[...new Set([...benchmarkView.models.map(model=>model.name),...Object.keys(comparisons)])];
  const codingAvailable=Boolean(benchmarkView.cases.coding);
  const graphKey=JSON.stringify([job.state,comparisons,benchmarkView.models,codingAvailable]);
  if(graphKey===benchmarkView.graphKey)return;
  benchmarkView.graphKey=graphKey;
  const results=$('benchmark-results');results.replaceChildren();
  if(!names.length)return;
  for(const [key,title,unit] of benchmarkGraphs){
    if(key==='coding'&&!codingAvailable)continue;
    const graph=document.createElement('section');graph.className='system-card benchmark-graph';
    const header=document.createElement('div');header.className='benchmark-graph-heading';
    const heading=document.createElement('h3');heading.textContent=title;
    const run=document.createElement('button');run.type='button';run.textContent='Run tests';
    run.dataset.category=key;
    run.setAttribute('aria-label','Run '+title.toLowerCase()+' tests');
    run.onclick=()=>startBenchmark(key);
    header.append(heading,run);graph.append(header);
    if(key==='audio'){
      const note=document.createElement('p');note.textContent='English and Russian synthetic speech, with clean and noisy samples. Score is based on word error rate.';graph.append(note);
    }
    const scale=key==='speed'?Math.max(1,...names.flatMap(name=>['cpu','gpu'].map(mode=>
      comparisons[name]?.speed?.summary?.[mode]?.generation_tokens_per_second||0))):100;
    const ranked=[...names].sort((a,b)=>{
      const first=benchmarkRank(comparisons[a]?.[key],key),second=benchmarkRank(comparisons[b]?.[key],key);
      return first===second?a.localeCompare(b):second-first;
    });
    for(const name of ranked){
      const row=document.createElement('div');row.className='benchmark-model-row';
      const label=document.createElement('b');label.textContent=name;row.append(label);
      const details=Object.hasOwn(comparisons,name)?comparisons[name][key]:undefined;
      const model=benchmarkView.models.find(candidate=>candidate.name===name);
      if(availableVersion&&!model){
        row.classList.add('benchmark-model-absent');
        label.title='Model is no longer installed';
      }
      const required=benchmarkCapabilities[key];
      if(details&&Object.hasOwn(details,'thinking')){
        const mode=details.thinking===true?'on':details.thinking===false?'off':details.thinking;
        const setting=document.createElement('small');setting.className='benchmark-thinking-result';
        setting.textContent='Thinking '+mode;row.append(setting);
      }
      if(details?.previousSource){
        const source=details.previousSource,label=document.createElement('p');
        const date=source.completed_at?new Date(source.completed_at).toLocaleDateString():null;
        label.textContent=['Previous run',source.version,date].filter(Boolean).join(' · ');
        label.title=source.report_id;row.append(label);
      }else if(details?.suite_version&&details.suite_version!==availableVersion){
        const source=document.createElement('small');source.textContent='Suite '+details.suite_version;
        row.append(source);
      }
      if(key==='speed'&&details?.summary){
        for(const mode of ['cpu','gpu'])
          row.append(benchmarkBar(mode.toUpperCase(),details.summary[mode]?.generation_tokens_per_second,scale,unit,mode));
        row.append(benchmarkDetails(details,unit,key));
      }else if(Number.isFinite(details?.score)){
        row.append(benchmarkBar('Score',details.score,scale,unit,null,details,key));
        if(details.by_check){
          const breakdown=document.createElement('p');
          const labels={answer:'Answer',decision:'Decision',verdict:'Verdict',evidence:'Sources',format:'Format'};
          breakdown.textContent=Object.entries(labels).flatMap(([check,label])=>{
            const count=details.by_check[check];
            return count?[label+' '+count.passed+'/'+count.total]:[];
          }).join(' · ');
          row.append(breakdown);
        }
        row.append(benchmarkDetails(details,unit,key));
      }else{
        const status=document.createElement('p');
        status.textContent=(details?.status==='unsupported'||(!details&&required&&Array.isArray(model?.capabilities)&&!model.capabilities.includes(required)))
          ?'Unsupported by model':details?.status==='unavailable'?(details.reason||'Unavailable'):
            details?.status==='failed'?'Benchmark failed':details?.status==='skipped'?'Skipped in this run':
              details?.status==='partial'?(details.cases?.length||0)+' cases recorded':'No result yet';
        row.append(status);
        appendBenchmarkCounts(row,details,key);
        if(details?.cases?.length)row.append(benchmarkDetails(details,unit,key));
      }
      graph.append(row);
    }
    results.append(graph);
  }
  updateBenchmarkControls();
}
function renderBenchmark(job){
  benchmarkView.job=job;
  state.benchmarkRunning=job.state==='running';state.benchmarkId=job.id||null;state.benchmarkModel=job.configuration?.parallel?'parallel processing':job.configuration?.model||(job.configuration?.models?job.configuration.models.length+' models':null);
  updateBackgroundGeneration();updateBenchmarkControls();
  const model=job.configuration?.parallel?'Parallel processing':job.configuration?.model;
  systemText('benchmark-status',job.state==='idle'?'Not running.':
    [model,job.message||job.state,job.checkpoint_warning].filter(Boolean).join(' · '));
  renderBenchmarkActivity(job);
  if(job.id)renderBenchmarkOutput(job);
  renderBenchmarkGraphs();
  clearTimeout(state.benchmarkTimer);
  if(state.benchmarkRunning)state.benchmarkTimer=setTimeout(refreshBenchmark,2000);
  updateComposer();
}
async function refreshBenchmark(){
  try{renderBenchmark(await api('/api/benchmarks/current'));}
  catch(err){if(state.benchmarkRunning){systemText('benchmark-status',`Cannot refresh benchmark: ${err.message}`);state.benchmarkTimer=setTimeout(refreshBenchmark,3000);}}
}
function setBenchmarkView(open){
  benchmarkView.open=open;
  $('benchmark-panel').classList.toggle('hidden',!open);
  $('system-status').classList.toggle('hidden',open);
  systemPanel.querySelector('.system-grid').classList.toggle('hidden',open);
  $('benchmark-view').setAttribute('aria-expanded',String(open));
  $('benchmark-view').textContent=open?'Computer load':'Benchmarks';
  systemText('system-heading',open?'Benchmarks':'Computer load');
  $('system-subtitle').classList.toggle('hidden',open);
  systemPanel.scrollTop=0;systemPanelContent.scrollTop=0;
  if(open){
    loadBenchmarkModels();refreshBenchmark();renderBenchmarkGraphs();
    const log=$('benchmark-log');log.scrollTop=log.scrollHeight;
    const output=$('benchmark-output');
    if(benchmarkView.outputFollow)output.scrollTop=output.scrollHeight;
  }
}
$('benchmark-view').onclick=()=>setBenchmarkView(!benchmarkView.open);
async function startBenchmark(category){
  const models=chosenBenchmarkModels();
  if(!models.length||benchmarkView.starting||state.benchmarkRunning)return;
  benchmarkView.starting=true;updateBenchmarkControls();
  const options=category?{category}:{new_only:$('benchmark-new-only').checked};
  if(category!=='speed'){
    const thinking=Object.fromEntries(models.flatMap(model=>{
      const mode=benchmarkView.thinkingChoices.get(model);
      return mode&&mode!=='benchmark-default'?[[model,mode]]:[];
    }));
    if(Object.keys(thinking).length)options.thinking=thinking;
  }
  try{renderBenchmark(await api('/api/benchmarks',{method:'POST',body:JSON.stringify({models,...options})}));}
  catch(err){systemText('benchmark-status',err.message);}
  finally{benchmarkView.starting=false;updateBenchmarkControls();}
}
$('benchmark-start').onclick=()=>startBenchmark();
$('benchmark-resume').onclick=async()=>{
  const job=benchmarkView.job;
  benchmarkView.starting=true;updateBenchmarkControls();
  try{renderBenchmark(await api('/api/benchmarks',{method:'POST',
    body:JSON.stringify({...job.configuration,resume_from:job.id})}));}
  catch(err){systemText('benchmark-status',err.message);}
  finally{benchmarkView.starting=false;updateBenchmarkControls();}
};
$('benchmark-download').onclick=()=>{
  const job=benchmarkView.job;
  if(!job.report)return;
  const url=URL.createObjectURL(new Blob([JSON.stringify(job.report,null,2)],{type:'application/json'}));
  const link=document.createElement('a');link.href=url;link.download=job.report_file||'benchmark-report.json';link.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
};
$('benchmark-stop').onclick=async()=>{
  $('benchmark-stop').disabled=true;
  try{await api(`/api/benchmarks/${encodeURIComponent(state.benchmarkId)}/cancel`,{method:'POST',body:'{}'});await refreshBenchmark();}
  catch(err){systemText('benchmark-status',err.message);}
  finally{$('benchmark-stop').disabled=false;}
};
function stopSystemPolling(){
  systemMonitor.epoch++;clearTimeout(systemMonitor.timer);systemMonitor.timer=null;
  systemMonitor.controller?.abort();systemMonitor.controller=null;
}
async function pollSystemMetrics(epoch){
  if(!systemMonitor.open||document.hidden||epoch!==systemMonitor.epoch)return;
  const controller=new AbortController();systemMonitor.controller=controller;
  const timeout=setTimeout(()=>controller.abort(),4500);let delay=1000;
  try{
    const result=await api('/api/system/metrics',{signal:controller.signal});
    if(systemMonitor.open&&epoch===systemMonitor.epoch)renderSystemMetrics(result);
  }catch(err){
    if(systemMonitor.open&&epoch===systemMonitor.epoch){systemPanel.classList.add('stale');systemText('system-status',`Monitoring unavailable; retrying.${systemMonitor.updated?' Last update '+new Date(systemMonitor.updated).toLocaleTimeString()+'.':''}`);delay=2000;}
  }finally{
    clearTimeout(timeout);if(systemMonitor.controller===controller)systemMonitor.controller=null;
    if(systemMonitor.open&&epoch===systemMonitor.epoch&&!document.hidden&&$('auth').classList.contains('hidden'))systemMonitor.timer=setTimeout(()=>pollSystemMetrics(epoch),delay);
  }
}
function resumeSystemPolling(){stopSystemPolling();if(systemMonitor.open&&!document.hidden)pollSystemMetrics(systemMonitor.epoch);}
function closeSystemDashboard(restoreFocus=true){
  systemMonitor.open=false;stopSystemPolling();systemPanel.classList.add('hidden');monitorTrigger.setAttribute('aria-expanded','false');
  if(restoreFocus)monitorTrigger.focus({preventScroll:true});
}
function openSystemDashboard(showBenchmarks=false){
  if(systemMonitor.open){
    if(showBenchmarks&&!benchmarkView.open)setBenchmarkView(true);
    return;
  }
  systemMonitor.open=true;systemMonitor.history=[];$('system-cpu-history').querySelector('polyline').setAttribute('points','');systemPanel.classList.remove('hidden');monitorTrigger.setAttribute('aria-expanded','true');
  setBenchmarkView(showBenchmarks);
  fitSystemDashboard();
  systemText('system-status','Connecting…');$('system-close').focus({preventScroll:true});resumeSystemPolling();
}
monitorTrigger.onclick=()=>systemMonitor.open?closeSystemDashboard():openSystemDashboard();
$('system-close').onclick=()=>closeSystemDashboard();
document.addEventListener('click',event=>{
  if(!desktopDashboard.matches||!systemMonitor.open||!event.detail)return;
  const target=event.target;
  if(systemPanel.contains(target)||monitorTrigger.contains(target))return;
  if(state.benchmarkRunning&&backgroundGeneration.contains(target))return;
  closeSystemDashboard(false);
},{capture:true});
systemPanel.addEventListener('keydown',event=>{if(event.key==='Escape'){event.preventDefault();event.stopPropagation();closeSystemDashboard();}});
document.addEventListener('keydown',event=>{if(event.key==='Escape'&&!event.target.closest('#image-viewer,#context-dialog,#auth')&&systemMonitor.open&&$('context-dialog').classList.contains('hidden')&&$('image-viewer').classList.contains('hidden'))closeSystemDashboard();});
document.addEventListener('visibilitychange',()=>{if(document.hidden){stopSystemPolling();}else if(systemMonitor.open)resumeSystemPolling();});

function renderGenerationControls() {
  const running=state.generating,meter=$('context-meter');
  $('device').disabled=state.busy||running;
  $('send').classList.toggle('hidden',running);
  $('stop').classList.toggle('hidden',!running);
  meter.classList.toggle('generating',running);
  meter.setAttribute('aria-busy',String(running));
  if(running){
    meter.removeAttribute('aria-valuenow');meter.setAttribute('aria-label','Generating answer');
    meter.setAttribute('aria-valuetext','Generating an answer. A dark-green Chevrolet Niva is driving past Ararat.');
    meter.title='Generating an answer';
  }else{
    const usage=state.lastContextUsage||{used_tokens:0,context_tokens:state.contextLimit,estimated:false};
    const used=usage.used_tokens||0,limit=usage.context_tokens||state.contextLimit;
    meter.setAttribute('aria-label','Context tokens used');meter.setAttribute('aria-valuenow',Math.min(used,limit));
    meter.setAttribute('aria-valuetext',`${usage.estimated?'Estimated ':''}${used} used, ${Math.max(0,limit-used)} free of ${limit} tokens`);
    meter.title=`${usage.estimated?'Estimated usage. ':''}${Math.max(0,limit-used).toLocaleString()} tokens free`;
  }
}

function imageError(text) {
  if(!text){$('image-errors').textContent='';return;}
  $('image-errors').textContent+=($('image-errors').textContent?'\n':'')+text;
}
function mediaCapability(item) {
  return item.mime_type === 'audio/wav' ? 'audio' : 'vision';
}
function unsupportedMedia(items) {
  return items.some(item=>!state.capabilities?.includes(mediaCapability(item)));
}
const recordingLimit=30;

function attachmentSlots() {
  return state.attachments.reduce((total,item)=>total+(item.slots||1),0);
}
function renderRecordingControls(supportsAudio,blocked) {
  const phase=audioRecording?.phase;
  const unavailable=!state.chat||blocked||state.deletingChats||!!state.editing;
  const record=$('record-audio');
  record.classList.toggle('hidden',!supportsAudio);
  recordingControls.classList.toggle('hidden',!phase);
  layoutRecordingControl();
  const recording=phase==='recording';
  record.disabled=phase?!recording:unavailable;
  record.textContent=recording?'Stop recording':'Record audio';
  record.classList.toggle('recording-active',recording);
  const status={
    requesting:'Waiting for microphone permission…',recording:'Recording',
    stopping:'Preparing voice clip…'
  }[phase]||'';
  $('cancel-recording').classList.toggle('hidden',!phase);
  $('recording-status').classList.toggle('hidden',!status);
  if($('recording-status').textContent!==status)$('recording-status').textContent=status;
  $('recording-time').classList.toggle('hidden',!recording);
}

function updateComposer() {
  renderGenerationControls();
  renderLoadModelState();
  const blocked=state.busy||state.benchmarkRunning||state.modelSaving||state.modelPreloading||state.modelUnloading;
  const toolsDisabled=$('disable-tools').checked;
  rawMode.disabled=blocked||!state.rawModeAvailable;
  $('disable-tools').disabled=blocked||rawMode.checked||!state.toolsDisableAvailable;
  if(toolsDisabled||!state.remoteHost)$('remote-mode').checked=false;
  const remote=$('remote-mode').checked;
  $('remote-mode').disabled=blocked||toolsDisabled||!!state.editing;
  remotePanel.classList.toggle('hidden',!remote);
  for(const id of ['remote-restore','remote-check','remote-snapshot'])$(id).disabled=blocked||!!state.remoteChecking;
  $('coding-mode').disabled=blocked||toolsDisabled||remote||!state.codingAvailable;
  $('enable-router').disabled=blocked||toolsDisabled||remote;
  document.querySelectorAll('.generation-settings-grid input').forEach(input=>input.disabled=blocked);
  const pending=!!audioRecording||state.attachments.some(a=>a.loading);
  $('model').disabled=blocked||!!audioRecording;
  loadModel.disabled=blocked||!!audioRecording||!$('model').value;
  $('unload-models').disabled=blocked;
  const supportsImages=state.capabilities?.includes('vision')===true;
  const supportsAudio=state.capabilities?.includes('audio')===true;
  mediaSettings.classList.toggle('hidden',!supportsImages&&!supportsAudio);
  if((!supportsImages&&!supportsAudio)||state.busy)mediaSettings.open=false;
  $('attach-audio').classList.toggle('hidden',!supportsAudio);
  renderRecordingControls(supportsAudio,blocked);
  $('attach-video').classList.toggle('hidden',!supportsImages);
  $('attach-images').classList.toggle('hidden',!supportsImages);
  $('show-image-link').classList.toggle('hidden',!supportsImages);
  $('image-capability').classList.toggle('hidden',!supportsImages);
  if(!supportsImages)$('image-link-row').classList.add('hidden');
  const unsupported=unsupportedMedia([...state.historyMedia,...state.attachments,...(state.editing?.attachments||[])]);
  $('send').disabled=!state.chat||blocked||state.deletingChats||pending||!!unsupported;
  for(const id of ['attach-images','show-image-link','add-image-link','attach-audio','attach-video']) $(id).disabled=!state.chat||blocked||state.deletingChats||!!state.editing||!!audioRecording;
  updateImageLinkInput();
  $('think').disabled=blocked||!state.capabilities?.includes('thinking');
  $('include-previous-thinking').disabled=blocked;
  document.querySelectorAll('.remove-image').forEach(button=>button.disabled=blocked);
  document.querySelectorAll('.answer-retry').forEach(button=>button.disabled=blocked||state.deletingChats||!!audioRecording||unsupportedMedia(state.historyMedia));
  document.querySelectorAll('.user-edit').forEach(button=>button.disabled=blocked||state.deletingChats||!!audioRecording);
}
function renderAttachments() {
  $('image-attachments').replaceChildren();
  for(const item of state.attachments){
    const card=document.createElement('div');card.className='attachment-card';
    if(item.thumbnail||(!item.loading&&mediaCapability(item)==='audio')){
      const preview=document.createElement('button');preview.type='button';preview.className='attachment-preview';
      preview.setAttribute('aria-label',`Preview ${item.name}`);
      if(item.thumbnail){
        const img=document.createElement('img');img.src=item.thumbnail;img.alt=item.name;preview.append(img);
      }else preview.textContent='Preview audio';
      preview.onclick=()=>openImagePreview(async()=>{
        const response=await fetch(`data:${item.mime_type};base64,${item.data}`);return response.blob();
      },preview);
      card.append(preview);
    }
    if(!item.thumbnail)card.classList.add('attachment-card-without-image');
    const name=document.createElement('span');name.className='attachment-name';
    name.textContent=item.loading?'Preparing attachment…':item.name;name.title=item.name;card.append(name);
    const remove=document.createElement('button');remove.type='button';remove.className='remove-image';remove.textContent='×';remove.setAttribute('aria-label',`Remove ${item.name}`);
    remove.onclick=()=>{item.controller?.abort();state.attachments=state.attachments.filter(a=>a.id!==item.id);renderAttachments();};
    card.append(remove);$('image-attachments').append(card);
  }
  updateComposer();
}
function clearAttachments() {
  cancelRecording();
  state.attachments.forEach(item=>item.controller?.abort());state.attachments=[];renderAttachments();
}
async function attachImage(source,name) {
  if(!state.chat||state.busy){imageError('Select a chat and wait for the current generation before adding attachments.');return false;}
  if(audioRecording||!state.capabilities?.includes('vision'))return false;
  if(attachmentSlots()>=4){imageError('Attach at most four media items per message.');return false;}
  const controller=new AbortController(),id=globalThis.crypto?.randomUUID?.()||`${Date.now()}-${Math.random()}`;
  const pending={id,name:name||'Online image',loading:true,controller};
  state.attachments.push(pending);renderAttachments();
  try {
    const data=await api('/api/images',{method:'POST',body:JSON.stringify(source),signal:controller.signal});
    if(!state.attachments.some(item=>item.id===id))return null;
    if(state.attachments.some(item=>item.id!==id&&item.data===data.image.data))throw new Error('This image is already attached.');
    const index=state.attachments.findIndex(item=>item.id===id);
    state.attachments[index]={...data.image,id,loading:false};renderAttachments();return true;
  } catch(err) {
    state.attachments=state.attachments.filter(item=>item.id!==id);renderAttachments();
    if(err.name==='AbortError')return null;
    imageError(`${name||'Image'}: ${err.message}`);
    return false;
  }
}
async function addFiles(files) {
  imageError('');const chatAtStart=state.chat;
  for(const file of files){
    if(file.size>32*1024*1024){imageError(`${file.name}: each image must be at most 32 MiB.`);continue;}
    if(file.type&&!['image/jpeg','image/png','image/webp'].includes(file.type)){imageError(`${file.name}: use JPEG, PNG or WebP.`);continue;}
    try {
      const data=await new Promise((resolve,reject)=>{const reader=new FileReader();reader.onload=()=>resolve(reader.result);reader.onerror=()=>reject(new Error('The file could not be read.'));reader.readAsDataURL(file);});
      if(chatAtStart!==state.chat)return;
      await attachImage({data,name:file.name},file.name);
    } catch(err){imageError(`${file.name}: ${err.message}`);}
  }
}
// Decode on the client and send only bounded, model-ready media.
async function audioUpload(file,maxSeconds=null) {
  const decoder=new OfflineAudioContext(1,1,16000);
  const decoded=await decoder.decodeAudioData(await file.arrayBuffer());
  if(!maxSeconds&&decoded.duration>recordingLimit)throw new Error('Choose an audio clip of at most 30 seconds.');
  const length=maxSeconds?Math.min(decoded.length,maxSeconds*16000):decoded.length;
  const context=new OfflineAudioContext(1,length,16000);
  const source=context.createBufferSource();source.buffer=decoded;source.connect(context.destination);source.start();
  const samples=(await context.startRendering()).getChannelData(0);
  const wav=new DataView(new ArrayBuffer(44+samples.length*2));
  const label=(offset,value)=>[...value].forEach((char,index)=>wav.setUint8(offset+index,char.charCodeAt(0)));
  label(0,'RIFF');wav.setUint32(4,wav.byteLength-8,true);label(8,'WAVE');label(12,'fmt ');
  wav.setUint32(16,16,true);wav.setUint16(20,1,true);wav.setUint16(22,1,true);
  wav.setUint32(24,16000,true);wav.setUint32(28,32000,true);
  wav.setUint16(32,2,true);wav.setUint16(34,16,true);label(36,'data');
  wav.setUint32(40,samples.length*2,true);
  samples.forEach((sample,index)=>wav.setInt16(44+index*2,Math.max(-32768,Math.min(32767,sample*32768)),true));
  const data=await new Promise((resolve,reject)=>{
    const reader=new FileReader();reader.onload=()=>resolve(reader.result);
    reader.onerror=()=>reject(new Error('Could not prepare the audio clip.'));
    reader.readAsDataURL(new Blob([wav.buffer],{type:'audio/wav'}));
  });
  return [{data,name:file.name}];
}

function waitForVideo(video,event,signal,start) {
  return new Promise((resolve,reject)=>{
    const cleanup=()=>{
      clearTimeout(timer);video.removeEventListener(event,ready);video.removeEventListener('error',failed);
      signal.removeEventListener('abort',aborted);
    };
    const ready=()=>{cleanup();resolve();};
    const failed=()=>{cleanup();reject(new Error('The browser could not decode this video.'));};
    const aborted=()=>{cleanup();reject(new DOMException('Attachment removed','AbortError'));};
    const timer=setTimeout(failed,12000);
    if(signal.aborted){aborted();return;}
    video.addEventListener(event,ready);video.addEventListener('error',failed);
    signal.addEventListener('abort',aborted);
    try { start(); } catch (error) { cleanup();reject(error); }
  });
}

async function videoUploads(file,signal) {
  const video=document.createElement('video');video.muted=true;video.preload='auto';
  const url=URL.createObjectURL(file);
  try {
    await waitForVideo(video,'loadeddata',signal,()=>{video.src=url;});
    if(!video.videoWidth||!Number.isFinite(video.duration)||video.duration<=0||video.duration>60)
      throw new Error('Choose a video clip of at most 60 seconds.');
    const canvas=document.createElement('canvas');
    const scale=Math.min(1,768/Math.max(video.videoWidth,video.videoHeight));
    canvas.width=Math.max(1,Math.round(video.videoWidth*scale));
    canvas.height=Math.max(1,Math.round(video.videoHeight*scale));
    const context=canvas.getContext('2d'),frames=[];
    for(let index=0;index<4;index++){
      const time=video.duration*(index+0.5)/4;
      await waitForVideo(video,'seeked',signal,()=>{video.currentTime=time;});
      context.drawImage(video,0,0,canvas.width,canvas.height);
      frames.push({data:canvas.toDataURL('image/jpeg',0.85),name:`Frame at ${time.toFixed(2)}s · ${file.name}`});
    }
    return frames;
  } finally {
    video.removeAttribute('src');video.load();URL.revokeObjectURL(url);
  }
}

async function uploadAttachment(source,signal) {
  const {image}=await api('/api/images',{method:'POST',body:JSON.stringify(source),signal});
  return image;
}

async function attachMediaFile(file,kind,maxSeconds=null) {
  const capability=kind==='audio'?'audio':'vision';
  if(!file||!state.chat||state.busy||state.editing||audioRecording||!state.capabilities?.includes(capability))return;
  imageError('');
  if(file.size>32*1024*1024){imageError('Choose a media file of at most 32 MiB.');return;}
  const slots=kind==='audio'?1:4;
  if(attachmentSlots()+slots>4){
    imageError(kind==='video'?'Remove other attachments before adding a video.':'Attach at most four media items per message.');return;
  }
  const controller=new AbortController(),signal=controller.signal;
  const id=globalThis.crypto?.randomUUID?.()||`${Date.now()}-${Math.random()}`;
  state.attachments.push({id,name:file.name,mime_type:kind==='audio'?'audio/wav':'image/jpeg',loading:true,controller,slots});
  renderAttachments();
  try {
    const uploads=kind==='audio'?await audioUpload(file,maxSeconds):await videoUploads(file,signal);
    if(signal.aborted)return;
    const results=await Promise.all(uploads.map(source=>uploadAttachment(source,signal)));
    const index=state.attachments.findIndex(item=>item.id===id);
    if(index<0)return;
    state.attachments.splice(index,1,...results.map((image,index)=>({...image,id:`${id}-${index}`,videoFrame:kind==='video'})));
  } catch(err) {
    state.attachments=state.attachments.filter(item=>item.id!==id);
    if(!signal.aborted)imageError(`${file.name}: ${err.message}`);
  } finally {
    renderAttachments();
  }
}

for(const kind of ['audio','video']){
  const input=$(`${kind}-file`);
  $(`attach-${kind}`).onclick=()=>input.click();
  input.onchange=()=>{attachMediaFile(input.files[0],kind);input.value='';};
}

function releaseMicrophone(recording) {
  clearInterval(recording.clock);
  clearTimeout(recording.deadline);
  recording.stream?.getTracks().forEach(track=>track.stop());
}

function cancelRecording() {
  const recording=audioRecording;
  if(!recording)return;
  audioRecording=null;
  if(recording.recorder&&recording.recorder.state!=='inactive')recording.recorder.stop();
  releaseMicrophone(recording);
  updateComposer();
}

function finishRecording(recording) {
  if(audioRecording!==recording||recording.phase!=='recording')return;
  recording.phase='stopping';
  recording.recorder.stop();
  releaseMicrophone(recording);
  updateComposer();
}

async function startRecording() {
  if(audioRecording||!state.chat||state.busy||state.benchmarkRunning||state.modelSaving||state.modelPreloading||
     state.deletingChats||state.editing||!state.capabilities?.includes('audio'))return;
  imageError('');
  if(!window.isSecureContext){
    imageError('Microphone recording requires HTTPS or localhost. You can still attach an audio file.');
    return;
  }
  if(!navigator.mediaDevices?.getUserMedia||typeof MediaRecorder!=='function'){
    imageError('Microphone recording is unavailable in this browser.');
    return;
  }
  if(attachmentSlots()>=4){
    imageError('Remove an attachment before recording audio.');
    return;
  }
  stopAnswerPlayback();
  const recording={phase:'requesting',chunks:[]};
  audioRecording=recording;mediaSettings.open=false;updateComposer();
  try {
    recording.stream=await navigator.mediaDevices.getUserMedia({audio:true});
    if(audioRecording!==recording){releaseMicrophone(recording);return;}
    const recorder=recording.recorder=new MediaRecorder(recording.stream);
    recorder.ondataavailable=event=>{if(event.data.size)recording.chunks.push(event.data);};
    recorder.onerror=()=>{
      if(audioRecording!==recording)return;
      cancelRecording();
      imageError('The browser could not finish recording audio.');
    };
    recorder.onstop=()=>{
      if(audioRecording!==recording)return;
      releaseMicrophone(recording);
      if(!recording.chunks.length){
        audioRecording=null;
        updateComposer();imageError('No audio was recorded.');return;
      }
      const file=new File(recording.chunks,'Voice recording',{
        type:recording.chunks[0].type||recorder.mimeType
      });
      audioRecording=null;
      attachMediaFile(file,'audio',recordingLimit);
      updateComposer();
    };
    recorder.start();
    recording.phase='recording';
    const started=performance.now();
    const updateTime=()=>{
      const elapsed=Math.min(recordingLimit,Math.floor((performance.now()-started)/1000));
      $('recording-time').textContent=`0:${String(elapsed).padStart(2,'0')} / 0:${recordingLimit}`;
    };
    updateTime();
    recording.clock=setInterval(updateTime,200);
    recording.deadline=setTimeout(()=>finishRecording(recording),recordingLimit*1000);
    updateComposer();
  } catch(error) {
    if(audioRecording!==recording)return;
    cancelRecording();
    imageError(error.name==='NotAllowedError'?'Microphone access was denied.':
      error.name==='NotFoundError'?'No microphone was found.':'The microphone could not be started.');
  }
}

$('record-audio').onclick=()=>{
  if(audioRecording)finishRecording(audioRecording);
  else startRecording();
};
$('cancel-recording').onclick=()=>{
  cancelRecording();
  (mobileComposer.matches||mediaSettings.open?$('record-audio'):mediaSummary).focus();
};
window.addEventListener('pagehide',cancelRecording);

function showThinkingOptions(select, options, preferred){
  const values=['auto',...(options.values||[])];
  select.replaceChildren(...values.map(value=>new Option(value==='auto'
    ?`Auto${options.default&&options.default!=='auto'?` (${options.default})`:''}`
    :value.charAt(0).toUpperCase()+value.slice(1),value)));
  select.value=values.includes(preferred)?preferred:'auto';
}

async function refreshCapabilities() {
  const request=++state.capabilityRequest;state.capabilities=null;updateComposer();
  $('image-capability').textContent='';
  try {
    const result=await api(`/api/models/capabilities?model=${encodeURIComponent($('model').value)}`);
    if(request!==state.capabilityRequest)return;
    state.capabilities=result.capabilities;
    state.thinkingOptions=result.thinking||{values:[],default:'auto',metadata:false};
    const preferred=state.savedThinking||$('think').value||state.lastThinking||'auto';
    showThinkingOptions($('think'),state.thinkingOptions,preferred);
    state.savedThinking=$('think').value;
    $('think').title=state.thinkingOptions.metadata
      ?'Options reported by this model through Ollama.'
      :state.capabilities.includes('thinking')?'Legacy control; this model does not report exact thinking options.':'This model has no thinking control.';
    $('image-capability').textContent=state.capabilities.includes('vision')?'Images supported · drop files or paste an image link':'';
  } catch(_err){if(request===state.capabilityRequest)$('image-capability').textContent='';}
  updateComposer();
}
async function changeModel(){
  const epoch=state.viewEpoch,chatId=state.chat,selected=$('model').value,previous=state.savedModel;
  preloadStatus.textContent='';
  state.modelSaving=true;updateComposer();modelStatus.textContent=chatId?'Saving model…':'';
  try{
    let result=null;
    if(chatId){
      result=await api(`/api/chats/${encodeURIComponent(chatId)}/model`,{method:'PATCH',body:JSON.stringify({model:selected})});
    }
    if(epoch!==state.viewEpoch||chatId!==state.chat)return;
    state.savedModel=selected;
    state.lastModel=selected;localStorage.setItem('ollamaLastModel',selected);
    const current=state.historyChats.find(chat=>chat.id===chatId);
    if(current){current.model=selected;renderChatList();$('chat-meta').textContent=`${current.turns} turns`;}
    if(Number.isInteger(result?.context_tokens)){state.contextLimit=result.context_tokens;updateContext();}
    if(result?.thinking){state.savedThinking=result.thinking;}
    modelStatus.textContent=chatId?`Using ${selected} for the next message.`:'';
  }catch(err){
    if(epoch!==state.viewEpoch||chatId!==state.chat)return;
    if(previous)$('model').value=previous;
    modelStatus.textContent=err.message;
  }finally{
    if(epoch===state.viewEpoch&&chatId===state.chat){
      await refreshCapabilities();
      if(epoch===state.viewEpoch&&chatId===state.chat){state.modelSaving=false;updateComposer();}
    }
  }
}
$('model').addEventListener('change',changeModel);
loadModel.onclick=async()=>{
  if(state.modelPreloading||state.busy||state.benchmarkRunning)return;
  const model=$('model').value,device=$('device').value==='gpu'?'gpu':'cpu';
  state.modelPreloading=true;modelStatus.textContent='';preloadStatus.textContent=`Loading ${model} into RAM…`;updateComposer();
  try{
    const result=await api('/api/models/preload',{method:'POST',body:JSON.stringify({model,device})});
    state.preloadedModel=result.model;state.preloadedDevice=result.device;
    state.residentModels=[result.model];
    preloadStatus.textContent=`${result.model} is loaded and ready on ${result.device.toUpperCase()}.`+
      (result.unloaded?.length?` Unloaded ${result.unloaded.join(', ')}.`:``);
  }catch(err){preloadStatus.textContent='';modelStatus.textContent=err.message;}
  finally{state.modelPreloading=false;updateComposer();refreshModelLoadStatus();}
};
$('unload-models').onclick=async()=>{
  if($('unload-models').disabled)return;
  state.modelUnloading=true;
  const status=$('unload-models-status');
  status.textContent='Unloading models…';
  updateComposer();
  try{
    const result=await api('/api/models/unload',{method:'POST'});
    state.preloadedModel=null;state.preloadedDevice=null;state.residentModels=result.resident_models;
    status.textContent=result.unloaded.length
      ?`Unloaded ${result.unloaded.length} ${result.unloaded.length===1?'model':'models'}.`
      :'No models are loaded.';
  }catch(error){status.textContent=error.message;}
  finally{state.modelUnloading=false;updateComposer();refreshModelLoadStatus();}
};
async function changeThinking(){
  const epoch=state.viewEpoch,chatId=state.chat,selected=$('think').value,previous=state.savedThinking||'auto';
  state.modelSaving=true;updateComposer();
  try{
    if(chatId)await api(`/api/chats/${encodeURIComponent(chatId)}/thinking`,{method:'PATCH',body:JSON.stringify({thinking:selected})});
    if(epoch!==state.viewEpoch||chatId!==state.chat)return;
    state.savedThinking=selected;state.lastThinking=selected;
    localStorage.setItem('ollamaLastThinking',selected);
    const current=state.historyChats.find(chat=>chat.id===chatId);if(current)current.thinking=selected;
  }catch(err){
    if(epoch===state.viewEpoch&&chatId===state.chat){$('think').value=previous;modelStatus.textContent=err.message;}
  }finally{
    if(epoch===state.viewEpoch&&chatId===state.chat){state.modelSaving=false;updateComposer();}
  }
}
$('think').addEventListener('change',changeThinking);
function syncTokenLimit(id){
  const readout=$(`${id}-value`);
  if(readout)readout.value=Number($(id).value).toLocaleString();
}
for(const id of ['setting-max-output','telegram-output']){
  $(id).addEventListener('input',()=>syncTokenLimit(id));
}
showGenerationSettings(state.lastGenerationSettings);
$('setting-temperature').addEventListener('input',syncGenerationTemperature);
document.querySelectorAll('.generation-settings-grid input').forEach(input=>input.addEventListener('change',()=>{
  state.lastGenerationSettings=readGenerationSettings();
  localStorage.setItem('ollamaLastGenerationSettings',JSON.stringify(state.lastGenerationSettings));
}));
$('include-previous-thinking').addEventListener('change',()=>{
  state.lastGenerationSettings=readGenerationSettings();
  localStorage.setItem('ollamaLastGenerationSettings',JSON.stringify(state.lastGenerationSettings));
});
$('attach-images').onclick=()=>$('image-files').click();
const faceDialog=$('face-comparison');
const faceForm=$('face-comparison-form');
const faceStatus=$('face-comparison-status');
const faceSubmit=$('face-comparison-submit');
const faceInputs=[$('face-photo-1'),$('face-photo-2')];
const facePreviews=[$('face-preview-1'),$('face-preview-2')];
let faceRequest=null;

function showFaceSimilarity(score) {
  // Lowest and highest SFace cosine thresholds in OpenCV's benchmark table.
  const referenceLow=0.212, referenceHigh=0.363;
  const title=document.createElement('strong');
  const detail=document.createElement('small');
  if(score<referenceLow){
    title.textContent='Unlikely match';
    detail.textContent='Below OpenCV’s reference thresholds.';
  } else if(score>=referenceHigh){
    title.textContent='Possible match';
    detail.textContent='Meets all of OpenCV’s reference thresholds.';
  } else {
    title.textContent='Inconclusive';
    detail.textContent='Falls between OpenCV’s reference thresholds.';
  }
  detail.textContent=`Similarity score: ${score.toFixed(3)}. ${detail.textContent}`;
  faceStatus.replaceChildren(title,detail);
}

function updateFacePreview(index) {
  const preview=facePreviews[index];
  if(preview.hasAttribute('src'))URL.revokeObjectURL(preview.src);
  preview.removeAttribute('src');
  const file=faceInputs[index].files[0];
  preview.hidden=!file;
  if(file)preview.src=URL.createObjectURL(file);
}
faceInputs.forEach((input,index)=>input.addEventListener('change',()=>{
  updateFacePreview(index);
  faceStatus.textContent='';
}));
$('compare-faces').onclick=()=>faceDialog.showModal();
$('face-comparison-close').onclick=()=>faceDialog.close();
faceDialog.addEventListener('close',()=>{
  faceRequest?.abort();
  faceRequest=null;
  faceForm.reset();
  faceInputs.forEach((input,index)=>{input.disabled=false;updateFacePreview(index);});
  faceSubmit.disabled=false;
  faceStatus.textContent='';
});
faceForm.addEventListener('submit',async event=>{
  event.preventDefault();
  if(faceRequest)return;
  const files=faceInputs.map(input=>input.files[0]);
  if(files.some(file=>!file||file.size>16*1024*1024)){
    faceStatus.textContent='Choose two images of at most 16 MiB each.';
    return;
  }
  const controller=new AbortController();
  faceRequest=controller;
  faceSubmit.disabled=true;
  faceInputs.forEach(input=>input.disabled=true);
  faceStatus.textContent='Comparing faces…';
  try {
    const photos=await Promise.all(files.map(file=>new Promise((resolve,reject)=>{
      const reader=new FileReader();
      reader.onload=()=>resolve(reader.result);
      reader.onerror=()=>reject(new Error('One of the photos could not be read.'));
      reader.readAsDataURL(file);
    })));
    const result=await api('/api/images/compare-faces',{
      method:'POST',body:JSON.stringify({photos}),signal:controller.signal
    });
    if(faceRequest===controller)showFaceSimilarity(result.similarity);
  } catch(error) {
    if(faceRequest===controller&&error.name!=='AbortError')faceStatus.textContent=error.message;
  } finally {
    if(faceRequest===controller){
      faceRequest=null;
      faceSubmit.disabled=false;
      faceInputs.forEach(input=>input.disabled=false);
    }
  }
});
$('image-files').onchange=()=>{addFiles([...$('image-files').files]);$('image-files').value='';};
$('show-image-link').onclick=()=>{
  $('image-link-row').classList.toggle('hidden');
  updateImageLinkInput();
  if(!$('image-url').disabled)$('image-url').focus();
};
async function addImageURL(){imageError('');const url=$('image-url').value.trim();if(!url){imageError('Paste a direct image link first.');return;}if(await attachImage({url},'Online image'))$('image-url').value='';}
$('add-image-link').onclick=addImageURL;
$('image-url').onkeydown=e=>{if(e.key==='Enter'){e.preventDefault();addImageURL();}};
$('prompt').addEventListener('paste',e=>{
  const files=[...(e.clipboardData?.files||[])];
  if(files.length){e.preventDefault();addFiles(files);return;}
  const text=e.clipboardData?.getData('text/plain').trim();
  if(!state.busy&&!$('prompt').value.trim()&&text&&/^https?:\/\/\S+$/i.test(text)){
    e.preventDefault();imageError('');attachImage({url:text},'Pasted image link').then(ok=>{if(ok===false&&!$('prompt').value)$('prompt').value=text;});
  }
});
function hasImageDrop(e){return [...(e.dataTransfer?.types||[])].some(type=>['Files','text/uri-list'].includes(type));}
document.addEventListener('dragover',e=>{if(hasImageDrop(e)){e.preventDefault();document.querySelector('.composer').classList.add('drag-over');}});
document.addEventListener('dragleave',e=>{if(!e.relatedTarget)document.querySelector('.composer').classList.remove('drag-over');});
document.addEventListener('drop',e=>{
  document.querySelector('.composer').classList.remove('drag-over');
  if(!hasImageDrop(e))return;e.preventDefault();
  if(e.dataTransfer.files.length){addFiles([...e.dataTransfer.files]);return;}
  const url=(e.dataTransfer.getData('text/uri-list')||e.dataTransfer.getData('text/plain')).split('\n').find(line=>line&&!line.startsWith('#'));
  if(url){imageError('');attachImage({url:url.trim()},'Dropped image link');}
});
let viewerURL=null,viewerFocus=null,imageViewerScale=null,imageViewerPan=null,imageViewerPinch=null;
const imageViewerViewport=$('image-viewer-viewport'),fullImage=$('full-image');
function imageViewerFitScale(){
  if(!fullImage.naturalWidth||!fullImage.naturalHeight)return 1;
  return Math.min(imageViewerViewport.clientWidth/fullImage.naturalWidth,
    imageViewerViewport.clientHeight/fullImage.naturalHeight)||1;
}
function renderImageViewerZoom(keepCenter=false){
  const usable=!fullImage.classList.contains('hidden')&&!!fullImage.naturalWidth;
  for(const id of ['image-viewer-zoom-out','image-viewer-zoom-in','image-viewer-fit','image-viewer-actual'])$(id).disabled=!usable;
  if(!usable){$('image-viewer-zoom-value').value='Fit';updateImageViewerPan();return;}
  const centerX=(imageViewerViewport.scrollLeft+imageViewerViewport.clientWidth/2)/Math.max(1,imageViewerViewport.scrollWidth);
  const centerY=(imageViewerViewport.scrollTop+imageViewerViewport.clientHeight/2)/Math.max(1,imageViewerViewport.scrollHeight);
  const scale=imageViewerScale??imageViewerFitScale();
  fullImage.style.width=`${Math.max(1,Math.floor(fullImage.naturalWidth*scale))}px`;
  $('image-viewer-zoom-value').value=`${Math.round(scale*100)}%${imageViewerScale===null?' · Fit':''}`;
  if(keepCenter){imageViewerViewport.scrollLeft=centerX*imageViewerViewport.scrollWidth-imageViewerViewport.clientWidth/2;
    imageViewerViewport.scrollTop=centerY*imageViewerViewport.scrollHeight-imageViewerViewport.clientHeight/2;}
  else if(imageViewerScale===null){imageViewerViewport.scrollLeft=0;imageViewerViewport.scrollTop=0;}
  updateImageViewerPan();
}
function updateImageViewerPan(){
  const canPan=!fullImage.classList.contains('hidden')&&!!fullImage.naturalWidth&&
    (imageViewerViewport.scrollWidth>imageViewerViewport.clientWidth||imageViewerViewport.scrollHeight>imageViewerViewport.clientHeight);
  fullImage.classList.toggle('is-pannable',canPan);
  if(!canPan)stopImageViewerPan();
}
function stopImageViewerPan(){
  if(!imageViewerPan)return;
  const {id}=imageViewerPan;imageViewerPan=null;imageViewerViewport.classList.remove('is-panning');
  if(fullImage.hasPointerCapture(id))fullImage.releasePointerCapture(id);
}
function zoomImageViewer(factor,anchor=null){
  const fit=imageViewerFitScale();
  imageViewerScale=Math.max(Math.min(.05,fit/8),Math.min(Math.max(8,fit*4),(imageViewerScale??fit)*factor));
  if(!anchor){renderImageViewerZoom(true);return;}
  const before=fullImage.getBoundingClientRect();
  const x=(anchor.clientX-before.left)/before.width,y=(anchor.clientY-before.top)/before.height;
  renderImageViewerZoom();
  const after=fullImage.getBoundingClientRect();
  imageViewerViewport.scrollLeft+=after.left+x*after.width-anchor.clientX;
  imageViewerViewport.scrollTop+=after.top+y*after.height-anchor.clientY;
}
fullImage.addEventListener('load',()=>{if(!$('image-viewer').classList.contains('hidden'))renderImageViewerZoom();});
fullImage.addEventListener('dragstart',event=>event.preventDefault());
fullImage.addEventListener('pointerdown',event=>{
  if(event.pointerType==='touch'||event.button!==0||imageViewerPan||!fullImage.classList.contains('is-pannable'))return;
  imageViewerPan={id:event.pointerId,x:event.clientX,y:event.clientY};
  imageViewerViewport.focus({preventScroll:true});fullImage.setPointerCapture(event.pointerId);
  imageViewerViewport.classList.add('is-panning');event.preventDefault();
});
fullImage.addEventListener('pointermove',event=>{
  if(imageViewerPan?.id!==event.pointerId)return;
  imageViewerViewport.scrollLeft+=imageViewerPan.x-event.clientX;
  imageViewerViewport.scrollTop+=imageViewerPan.y-event.clientY;
  imageViewerPan.x=event.clientX;imageViewerPan.y=event.clientY;
});
for(const type of ['pointerup','pointercancel','lostpointercapture'])fullImage.addEventListener(type,event=>{
  if(imageViewerPan?.id===event.pointerId)stopImageViewerPan();
});
imageViewerViewport.addEventListener('wheel',event=>{
  if(!event.deltaY||fullImage.classList.contains('hidden')||!fullImage.naturalWidth)return;
  event.preventDefault();
  const units=event.deltaMode===1?40:event.deltaMode===2?imageViewerViewport.clientHeight:1;
  zoomImageViewer(Math.exp(-Math.max(-160,Math.min(160,event.deltaY*units))/480),event);
},{passive:false});
function imageViewerTouchGeometry(touches){
  const first=touches[0],second=touches[1],dx=second.clientX-first.clientX,dy=second.clientY-first.clientY;
  return {distance:Math.hypot(dx,dy),anchor:{clientX:(first.clientX+second.clientX)/2,clientY:(first.clientY+second.clientY)/2}};
}
imageViewerViewport.addEventListener('touchstart',event=>{
  if(event.touches.length!==2||fullImage.classList.contains('hidden')||!fullImage.naturalWidth)return;
  event.preventDefault();imageViewerPinch=imageViewerTouchGeometry(event.touches);
},{passive:false});
imageViewerViewport.addEventListener('touchmove',event=>{
  if(event.touches.length<2||fullImage.classList.contains('hidden')||!fullImage.naturalWidth)return;
  event.preventDefault();const current=imageViewerTouchGeometry(event.touches);
  if(imageViewerPinch?.distance>0&&current.distance>0)zoomImageViewer(current.distance/imageViewerPinch.distance,current.anchor);
  imageViewerPinch=current;
},{passive:false});
for(const type of ['touchend','touchcancel'])imageViewerViewport.addEventListener(type,event=>{
  if(event.touches.length<2)imageViewerPinch=null;
},{passive:true});
$('image-viewer-zoom-out').onclick=()=>zoomImageViewer(.8);
$('image-viewer-zoom-in').onclick=()=>zoomImageViewer(1.25);
$('image-viewer-fit').onclick=()=>{imageViewerScale=null;renderImageViewerZoom();};
$('image-viewer-actual').onclick=()=>{imageViewerScale=1;renderImageViewerZoom(true);};
function closeImageViewer(){
  $('image-viewer').classList.add('hidden');fullImage.removeAttribute('src');fullImage.style.width='';
  imageViewerScale=null;imageViewerPinch=null;stopImageViewerPan();imageViewerViewport.scrollTo(0,0);
  const audio=$('full-audio');audio.pause();audio.removeAttribute('src');audio.load();
  if(viewerURL)URL.revokeObjectURL(viewerURL);viewerURL=null;viewerFocus?.focus();
}
async function openImagePreview(load,origin) {
  try{
    const blob=await load();if(viewerURL)URL.revokeObjectURL(viewerURL);
    viewerFocus=origin;viewerURL=URL.createObjectURL(blob);
    const audio=blob.type==='audio/wav';
    fullImage.classList.toggle('hidden',audio);imageViewerViewport.classList.toggle('hidden',audio);
    $('image-viewer-zoom-controls').classList.toggle('hidden',audio);
    $('full-audio').classList.toggle('hidden',!audio);
    imageViewerScale=null;imageViewerPinch=null;
    fullImage.removeAttribute('src');fullImage.style.width='';
    $(audio?'full-audio':'full-image').src=viewerURL;
    $('image-viewer').classList.remove('hidden');$('close-image-viewer').focus();
    if(!audio&&fullImage.complete&&fullImage.naturalWidth)renderImageViewerZoom();
  }catch(err){imageError(err.message);}
}
$('close-image-viewer').onclick=closeImageViewer;
$('image-viewer').onkeydown=e=>{
  if(e.key==='Escape'){closeImageViewer();return;}
  if(e.key!=='Tab')return;
  const focusable=[$('close-image-viewer'),$('image-viewer-zoom-out'),$('image-viewer-zoom-in'),$('image-viewer-fit'),$('image-viewer-actual')]
    .filter(el=>!el.disabled&&!el.closest('.hidden'));
  const first=focusable[0],last=focusable.at(-1);
  if(e.shiftKey&&document.activeElement===first){e.preventDefault();last.focus();}
  else if(!e.shiftKey&&document.activeElement===last){e.preventDefault();first.focus();}
};
function savedImages(container,attachments,load){
  if(!attachments?.length)return;
  const group=document.createElement('div');group.className='saved-images';
  attachments.forEach((item,index)=>{
    if(mediaCapability(item)==='audio'){
      const button=document.createElement('button');button.type='button';button.className='saved-image';
      button.textContent=item.name||'Audio clip';button.onclick=()=>openImagePreview(()=>load(index),button);
      group.append(button);return;
    }
    const button=document.createElement('button');button.type='button';button.className='saved-image';button.title=item.name||'Image';
    const img=document.createElement('img');img.alt=item.name||'Image';
    if(item.thumbnail?.startsWith('data:image/jpeg;base64,'))img.src=item.thumbnail;
    button.append(img);button.onclick=()=>openImagePreview(()=>load(index),button);group.append(button);
  });container.prepend(group);
}

function updateContext(usage) {
  if (!usage) usage={used_tokens:0,context_tokens:state.contextLimit,estimated:false};
  state.lastContextUsage=usage;
  state.contextLimit=usage.context_tokens||state.contextLimit;
  const used=Math.max(0,usage.used_tokens||0), limit=state.contextLimit;
  $('context-used').style.width=`${Math.min(100,100*used/limit)}%`;
  $('context-label').textContent=`${usage.estimated?'≈ ':''}${used.toLocaleString()} / ${limit.toLocaleString()} tokens`;
  $('context-meter').setAttribute('aria-valuemax',limit);
  $('context-meter').setAttribute('aria-valuenow',Math.min(used,limit));
  $('context-meter').setAttribute('aria-valuetext',`${usage.estimated?'Estimated ':''}${used} used, ${Math.max(0,limit-used)} free of ${limit} tokens`);
  renderGenerationControls();
}
function updateContextChoices(data) {
  const allowed=Array.isArray(data.allowed_factors)?data.allowed_factors:[1.5,2];
  const targets=Array.isArray(data.allowed_context_tokens)?data.allowed_context_tokens:[];
  const factorTargets=[Math.ceil(data.context_tokens*1.5),data.context_tokens*2];
  const safeTarget=targets.find(value=>Number.isInteger(value)&&!factorTargets.includes(value));
  $('context-double').disabled=!allowed.includes(2);
  $('context-half').disabled=!allowed.includes(1.5);
  $('context-safe').hidden=!Number.isInteger(safeTarget);
  $('context-safe').disabled=!Number.isInteger(safeTarget);
  $('context-safe').dataset.contextTokens=Number.isInteger(safeTarget)?String(safeTarget):'';
  $('context-safe').textContent=Number.isInteger(safeTarget)
    ?`RAM-safe increase — ${safeTarget.toLocaleString()} tokens`:'Use RAM-safe context';
  $('context-cancel').disabled=false;
}
function contextDialog(data) {
  updateContext(data);
  state.contextDecision=data;
  $('context-details').textContent=`${data.estimated?'Estimated ':''}tokens used: ${data.used_tokens.toLocaleString()} / ${data.context_tokens.toLocaleString()}.`+
    (data.required_tokens?` Input plus reserved output needs approximately ${data.required_tokens.toLocaleString()} tokens.`:'');
  const gib=value=>value==null?'unavailable':`${(value/1073741824).toFixed(2)} GiB`;
  $('context-memory').textContent=`RAM used: ${gib(data.memory.used_bytes)} · Available: ${gib(data.memory.free_bytes)} · Total: ${gib(data.memory.total_bytes)}`;
  $('context-double').textContent=`×2 — ${(data.context_tokens*2).toLocaleString()} tokens`;
  $('context-half').textContent=`×1.5 — ${Math.ceil(data.context_tokens*1.5).toLocaleString()} tokens`;
  $('context-error').textContent='';
  updateContextChoices(data);
  $('context-dialog').classList.remove('hidden');
  document.querySelector('.context-choices button:not(:disabled)')?.focus();
}
async function chooseContext(factor) {
  if(!state.contextDecision)return;
  document.querySelectorAll('.context-choices button').forEach(b=>b.disabled=true);
  try {
    if(factor===null) await api(`/api/chats/${encodeURIComponent(state.chat)}/cancel`,{method:'POST',body:'{}'});
    else {
      const choice=typeof factor==='object'?factor:{factor};
      const result=await api(`/api/chats/${encodeURIComponent(state.chat)}/context`,{
        method:'POST',body:JSON.stringify({...choice,request_id:state.contextDecision.request_id})});
      state.contextLimit=result.context_tokens;
    }
    state.contextDecision=null;
    $('context-dialog').classList.add('hidden');
  } catch(err) {
    $('context-error').textContent=err.message;
    if(Array.isArray(err.data?.allowed_factors))state.contextDecision.allowed_factors=err.data.allowed_factors;
    if(Array.isArray(err.data?.allowed_context_tokens))state.contextDecision.allowed_context_tokens=err.data.allowed_context_tokens;
    updateContextChoices(state.contextDecision);
  }
}
$('context-double').onclick=()=>chooseContext(2);
$('context-half').onclick=()=>chooseContext(1.5);
$('context-safe').onclick=()=>chooseContext({context_tokens:Number($('context-safe').dataset.contextTokens)});
$('context-cancel').onclick=()=>chooseContext(null);
$('context-dialog').onkeydown=e=>{
  if(e.key==='Escape'){e.preventDefault();chooseContext(null);}
  if(e.key==='Tab'){
    const buttons=[...document.querySelectorAll('.context-choices button:not(:disabled)')];
    if(!buttons.length){e.preventDefault();return;}
    if(e.shiftKey&&document.activeElement===buttons[0]){e.preventDefault();buttons.at(-1).focus();}
    else if(!e.shiftKey&&document.activeElement===buttons.at(-1)){e.preventDefault();buttons[0].focus();}
  }
};

const historyToggle=document.createElement('button');
historyToggle.id='history-toggle'; historyToggle.className='history-toggle';
historyToggle.type='button';
const historyToggleText=document.createElement('span');historyToggleText.textContent='☰ Chats';
const historyToggleArrow=document.createElement('span');historyToggleArrow.className='history-toggle-arrow';historyToggleArrow.textContent='→';
historyToggle.append(historyToggleText,historyToggleArrow);
historyToggle.setAttribute('aria-label','Open chat history');
historyToggle.setAttribute('aria-expanded','false');
document.querySelector('header').prepend(historyToggle);
const historyOverlay=document.createElement('button');
historyOverlay.type='button'; historyOverlay.className='history-overlay hidden';
historyOverlay.setAttribute('aria-label','Close chat history'); document.body.append(historyOverlay);
const historySwipeEdge=document.createElement('div');historySwipeEdge.className='history-swipe-edge';
historySwipeEdge.setAttribute('aria-hidden','true');document.body.append(historySwipeEdge);
function setHistoryMenu(open) {
  document.querySelector('aside').classList.toggle('open',open);
  historyOverlay.classList.toggle('hidden',!open);
  historyToggle.setAttribute('aria-expanded',String(open));
  historyToggle.setAttribute('aria-label',open?'Close chat history':'Open chat history');
  historyToggleArrow.textContent=open?'←':'→';
}
historyToggle.onclick=()=>setHistoryMenu(!document.querySelector('aside').classList.contains('open'));
historyOverlay.onclick=()=>setHistoryMenu(false);
document.addEventListener('keydown',event=>{if(event.key==='Escape')setHistoryMenu(false);});

let historySwipe=null;
function startHistorySwipe(event,opening){
  if(event.pointerType==='mouse'||event.target.matches('input[type="range"]')||!matchMedia('(max-width:720px)').matches)return;
  historySwipe={id:event.pointerId,x:event.clientX,y:event.clientY,opening};
  event.currentTarget.setPointerCapture?.(event.pointerId);
}
function moveHistorySwipe(event){
  if(!historySwipe||event.pointerId!==historySwipe.id)return;
  const dx=event.clientX-historySwipe.x,dy=event.clientY-historySwipe.y;
  if(Math.abs(dx)>12&&Math.abs(dx)>Math.abs(dy)*1.25)event.preventDefault();
}
function finishHistorySwipe(event){
  if(!historySwipe||event.pointerId!==historySwipe.id)return;
  const gesture=historySwipe;historySwipe=null;
  const dx=event.clientX-gesture.x,dy=event.clientY-gesture.y;
  if(Math.abs(dx)<36||Math.abs(dx)<Math.abs(dy)*1.15)return;
  if(gesture.opening&&dx>0)setHistoryMenu(true);
  else if(!gesture.opening&&dx<0)setHistoryMenu(false);
}
historySwipeEdge.addEventListener('pointerdown',event=>startHistorySwipe(event,true));
document.querySelector('main').addEventListener('pointerdown',event=>startHistorySwipe(event,true));
document.querySelector('aside').addEventListener('pointerdown',event=>startHistorySwipe(event,false));
historyOverlay.addEventListener('pointerdown',event=>startHistorySwipe(event,false));
document.addEventListener('pointermove',moveHistorySwipe,{passive:false});
document.addEventListener('pointerup',finishHistorySwipe);
document.addEventListener('pointercancel',()=>{historySwipe=null;});

// Android WebView versions vary in Pointer Events delivery. Keep a direct
// touch fallback so the same gesture works in the native client.
let historyTouchSwipe=null;
function startHistoryTouch(event,opening){
  if(event.touches.length!==1||event.target.matches('input[type="range"]')||!matchMedia('(max-width:720px)').matches)return;
  const touch=event.touches[0];historyTouchSwipe={x:touch.clientX,y:touch.clientY,opening};
}
function moveHistoryTouch(event){
  if(!historyTouchSwipe||event.touches.length!==1)return;
  const touch=event.touches[0],dx=touch.clientX-historyTouchSwipe.x,dy=touch.clientY-historyTouchSwipe.y;
  if(Math.abs(dx)>10&&Math.abs(dx)>Math.abs(dy)*1.15)event.preventDefault();
}
function finishHistoryTouch(event){
  if(!historyTouchSwipe)return;
  const gesture=historyTouchSwipe;historyTouchSwipe=null;
  const touch=event.changedTouches[0];if(!touch)return;
  const dx=touch.clientX-gesture.x,dy=touch.clientY-gesture.y;
  if(Math.abs(dx)<36||Math.abs(dx)<Math.abs(dy)*1.15)return;
  if(gesture.opening&&dx>0)setHistoryMenu(true);
  else if(!gesture.opening&&dx<0)setHistoryMenu(false);
}
for(const [target,opening] of [[document.querySelector('main'),true],[document.querySelector('aside'),false],[historyOverlay,false]]){
  target.addEventListener('touchstart',event=>startHistoryTouch(event,opening),{passive:true});
  target.addEventListener('touchmove',moveHistoryTouch,{passive:false});
  target.addEventListener('touchend',finishHistoryTouch,{passive:true});
  target.addEventListener('touchcancel',()=>{historyTouchSwipe=null;},{passive:true});
}

async function loadTaskLimit(){
  try{
    const settings=await api('/api/tasks/settings');
    $('task-limit').value=settings.limit;
    $('task-limit').disabled=$('save-task-limit').disabled=!settings.configurable;
    $('task-limit-status').textContent=settings.configurable?'':'Change this limit on localhost or with a web token.';
  }catch(err){$('task-limit-status').textContent=err.message;}
}
generationSettings.addEventListener('toggle',()=>{
  if(generationSettings.open){mediaSettings.open=false;loadTaskLimit();}
});
$('save-task-limit').onclick=async()=>{
  const input=$('task-limit');
  if(!input.value||!input.reportValidity())return;
  try{
    await api('/api/tasks/settings',{method:'PUT',body:JSON.stringify({limit:input.valueAsNumber})});
    $('task-limit-status').textContent='Task limit saved.';
  }catch(err){$('task-limit-status').textContent=err.message;}
};
let taskResultsKey='';
function clearTaskResults(){
  taskResultsKey='';
  $('task-results').open=false;
  $('task-results').classList.add('hidden');
  $('task-results-list').replaceChildren();
}
async function refreshTaskResults(){
  const id=state.chat,epoch=state.viewEpoch;
  if(!id||document.hidden)return;
  try{
    const {results}=await api(`/api/chats/${encodeURIComponent(id)}/tasks`);
    if(state.chat!==id||state.viewEpoch!==epoch)return;
    const key=results.map(result=>result.id).join(',');
    if(key===taskResultsKey)return;
    const hadResults=!!taskResultsKey;
    taskResultsKey=key;
    $('task-results').classList.toggle('hidden',!results.length);
    $('task-results-label').textContent=`Scheduled task results (${results.length})`;
    $('task-results-list').replaceChildren(...results.map(result=>{
      const entry=document.createElement('p');
      entry.textContent=`Task ${result.id}\n${result.result}`;
      return entry;
    }));
    if(!hadResults&&results.length)$('task-results').open=true;
  }catch{/* Task status polling is independent of chat. */}
}
setInterval(refreshTaskResults,5000);
const settingsSummary=generationSettings.querySelector('summary');
const settingsGestureArea=$('prompt-form');
let settingsSwipe=null;
settingsGestureArea.addEventListener('touchstart',event=>{
  settingsSwipe=null;
  if(event.touches.length!==1||event.target.matches('input[type="range"]')||!matchMedia('(max-width:720px)').matches)return;
  const eligible=generationSettings.open
    ?generationSettings.contains(event.target)
    :settingsSummary.contains(event.target)||event.target===$('prompt');
  if(!eligible)return;
  const touch=event.touches[0];
  settingsSwipe={x:touch.clientX,y:touch.clientY,closing:generationSettings.open};
},{passive:true});
function settingsSwipeDistance(touch){
  if(!settingsSwipe||!touch)return 0;
  const dx=touch.clientX-settingsSwipe.x,dy=touch.clientY-settingsSwipe.y;
  const correctDirection=settingsSwipe.closing?dy>0:dy<0;
  return correctDirection&&Math.abs(dy)>Math.abs(dx)*1.25?dy:0;
}
settingsGestureArea.addEventListener('touchmove',event=>{
  if(event.touches.length!==1){settingsSwipe=null;return;}
  if(Math.abs(settingsSwipeDistance(event.touches[0]))>10&&event.cancelable)event.preventDefault();
},{passive:false});
settingsGestureArea.addEventListener('touchend',event=>{
  const dy=settingsSwipeDistance(event.changedTouches[0]);
  settingsSwipe=null;
  if(Math.abs(dy)<36)return;
  if(event.cancelable)event.preventDefault();
  const focused=document.activeElement;
  if(settingsGestureArea.contains(focused)&&focused.matches('textarea,input'))focused.blur();
  updateMessages(()=>{generationSettings.open=dy<0;});
},{passive:false});
settingsGestureArea.addEventListener('touchcancel',()=>{settingsSwipe=null;},{passive:true});

function encodedToken() {
  const bytes = new TextEncoder().encode(state.token);
  let binary = ''; for (const byte of bytes) binary += String.fromCharCode(byte);
  return btoa(binary);
}
const authHeaders = () => ({ 'X-Ollama-Token': encodedToken(), 'Content-Type': 'application/json' });

async function api(path, options={}) {
  const response = await fetch(path, { ...options, headers: { ...authHeaders(), ...(options.headers||{}) } });
  if (response.status === 401) { $('auth').classList.remove('hidden'); throw new Error('Invalid access token'); }
  const contentType=response.headers.get('content-type')||'';
  let data;
  if(contentType.includes('application/json')){
    try{data=await response.json();}catch(_error){throw new Error(`Server returned invalid JSON (HTTP ${response.status}).`);}
  }else{
    // Flask's default 404/500 pages are HTML. Do not expose their markup or a
    // misleading JSON parser error when browser and backend versions differ.
    await response.text();
    throw new Error(response.status===404
      ?'This setting is not supported by the running server yet. Please retry after the server updates.'
      :`Server returned an unexpected response (HTTP ${response.status}).`);
  }
  if (!response.ok) {
    const error=new Error(data.error || `HTTP ${response.status}`);
    error.data=data;
    throw error;
  }
  return data;
}

function followsLatest(box=$('messages')){
  return box.scrollHeight-box.scrollTop-box.clientHeight<=1;
}
function scrollToLatest(){
  const box=$('messages');box.scrollTop=box.scrollHeight;
}
function updateMessages(update){
  const follow=followsLatest();
  update();
  if(follow)scrollToLatest();
}
function messageViewport(temporary){
  const box=$('messages');
  const top=box.getBoundingClientRect().top;
  const anchor=[...box.querySelectorAll('.message')].find(node=>
    node!==temporary&&node.getBoundingClientRect().bottom>top);
  return {anchor, offset:anchor?top-anchor.getBoundingClientRect().top:0, scrollTop:box.scrollTop};
}
function restoreMessageViewport(view,anchor=view.anchor){
  const box=$('messages');
  if(!anchor?.isConnected){box.scrollTop=view.scrollTop;return;}
  const bounds=anchor.getBoundingClientRect();
  const offset=Math.min(view.offset,Math.max(0,bounds.height-1));
  box.scrollTop+=bounds.top-box.getBoundingClientRect().top+offset;
}

function message(kind, text, label, target=$('messages')) {
  const node = document.createElement('div'); node.className = `message ${kind}`;
  if (label) { const tag=document.createElement('span'); tag.className='label'; tag.textContent=label; node.append(tag); }
  const content=document.createElement('span'); content.textContent=text || ''; node.append(content);
  updateMessages(()=>target.append(node));
  return content;
}

function thinkingMessage(text='',expanded=true,target=$('messages')) {
  const details=document.createElement('details');details.className='message thinking thinking-disclosure';details.open=expanded;details.dataset.live=expanded?'true':'false';
  const summary=document.createElement('summary');summary.textContent=expanded?'Hide thinking':'Show thinking';
  const content=document.createElement('div');content.className='thinking-content';content.textContent=text;
  details.append(summary,content);messageCopyActions(content,'thinking');details.addEventListener('toggle',()=>{summary.textContent=details.open?'Hide thinking':'Show thinking';});
  updateMessages(()=>target.append(details));
  return {details,content};
}
function fallbackCopy(text) {
  const field=document.createElement('textarea');field.value=text;field.readOnly=true;
  field.style.position='fixed';field.style.left='-9999px';field.setAttribute('aria-hidden','true');
  const focus=document.activeElement;document.body.append(field);field.focus({preventScroll:true});field.select();
  let copied=false;try{copied=document.execCommand('copy');}finally{field.remove();focus?.focus({preventScroll:true});}
  if(!copied)throw new Error('Automatic copy failed. Select the text and copy it manually.');
}
function copyButton(content,feedback,kind){
  const copy=document.createElement('button');copy.type='button';copy.className=`${kind}-copy`;copy.textContent='Copy';
  const label=kind==='user'?'message':kind==='thinking'?'thinking':'answer';
  copy.setAttribute('aria-label',`Copy ${label}`);
  copy.onclick=async()=>{
    const text=content.textContent;if(!text){feedback.textContent=`No ${label} to copy yet.`;return;}
    try{
      if(navigator.clipboard?.writeText&&window.isSecureContext){
        try{await navigator.clipboard.writeText(text);}catch(_){fallbackCopy(text);}
      }else fallbackCopy(text);
      feedback.textContent='Copied';
      setTimeout(()=>{if(feedback.textContent==='Copied')feedback.textContent='';},2000);
    }catch(err){feedback.textContent=err.message;}
  };
  return copy;
}
function messageCopyActions(content,kind){
  const actions=document.createElement('div');actions.className=`${kind}-actions`;
  const feedback=document.createElement('span');feedback.className='answer-action-feedback';feedback.setAttribute('role','status');
  const copy=copyButton(content,feedback,kind);
  if(kind==='user')copy.disabled=!content.textContent;
  actions.append(copy,feedback);content.parentElement.append(actions);
  return actions;
}
let answerPlayback=null;

function stopAnswerPlayback() {
  const playback=answerPlayback;
  if(!playback)return;
  answerPlayback=null;
  playback.controller.abort();
  if(playback.player){
    playback.player.pause();
    playback.player.removeAttribute('src');
    playback.player.remove();
  }
  if(playback.url)URL.revokeObjectURL(playback.url);
  playback.button.textContent='Read aloud';
  playback.feedback.textContent='';
}
window.addEventListener('pagehide',stopAnswerPlayback);

async function readAnswerAloud(content,button,feedback) {
  if(audioRecording)return;
  if(answerPlayback?.button===button){stopAnswerPlayback();return;}
  stopAnswerPlayback();
  const playback={controller:new AbortController(),button,feedback};
  answerPlayback=playback;
  button.textContent='Cancel audio';
  feedback.textContent='Preparing audio…';
  try{
    const response=await fetch('/api/speech',{
      method:'POST',headers:authHeaders(),signal:playback.controller.signal,
      body:JSON.stringify({text:content.textContent,voice:$('setting-speech-voice')?.value||'auto'})
    });
    if(response.status===401)$('auth').classList.remove('hidden');
    if(!response.ok){
      const details=await response.json().catch(()=>null);
      throw new Error(details?.error||'The server could not prepare audio.');
    }
    const audio=await response.blob();
    if(answerPlayback!==playback)return;
    const player=document.createElement('audio');
    playback.player=player;
    playback.url=URL.createObjectURL(audio);
    player.className='answer-player';player.controls=true;player.src=playback.url;
    player.setAttribute('aria-label','Read-aloud playback');
    player.onended=()=>{if(answerPlayback===playback)stopAnswerPlayback();};
    player.onerror=()=>{
      if(answerPlayback!==playback)return;
      stopAnswerPlayback();
      feedback.textContent='The browser could not play this audio.';
    };
    button.parentElement.append(player);
    button.textContent='Stop audio';
    feedback.textContent='';
    try{await player.play();}
    catch(_error){
      if(answerPlayback===playback){
        feedback.textContent='Press Play to listen.';
      }
    }
  }catch(error){
    if(answerPlayback!==playback)return;
    stopAnswerPlayback();
    feedback.textContent=error.message;
  }
}

function answerActions(content,retry,streaming=false) {
  const actions=document.createElement('div');actions.className='answer-actions';
  const speak=document.createElement('button');speak.type='button';speak.className='answer-speak';speak.textContent='Read aloud';
  speak.disabled=streaming||!content.textContent.trim();
  speak.hidden=!state.speechAvailable;
  const again=document.createElement('button');again.type='button';again.className='answer-retry';again.textContent='Retry';
  const feedback=document.createElement('span');feedback.className='answer-action-feedback';feedback.setAttribute('role','status');
  const copy=copyButton(content,feedback,'answer');
  speak.onclick=()=>readAnswerAloud(content,speak,feedback);
  again.onclick=()=>retry();actions.append(copy,speak,again,feedback);content.parentElement.append(actions);
  updateComposer();return {copy,speak,again};
}
function workspaceMetric(turn){
  if(!turn.workspace_status)return '';
  const count=turn.workspace_files_changed?.length||0;
  if(turn.workspace_status==='changed')return ` · ${count} file${count===1?'':'s'} changed`;
  if(turn.workspace_status==='inspected')return ' · workspace inspected; no files changed';
  return ` · workspace incomplete${count?`; ${count} file${count===1?'':'s'} changed`:''}`;
}
function persistedRetry(turn,turnIndex,chatId) {
  return wikipediaSelection=>{
    if(state.chat!==chatId||state.busy||state.deletingChats)return;
    generateTurn({text:turn.instruction,previews:turn.attachments||[],
      remote_host:turn.remote_host,coding_mode:!!turn.coding_mode,router_disabled:!!turn.router_disabled,
      retry:{retry_turn:turnIndex,retry_key:turn.retry_key,
        ...(wikipediaSelection?{wikipedia_selection:{title:wikipediaSelection.title,lang:wikipediaSelection.lang}}:{})},
      selectionLabel:wikipediaSelection?`Selected Wikipedia article: ${wikipediaSelection.title}`:undefined,
      imageLoader:async index=>{
        const response=await fetch(`/api/chats/${encodeURIComponent(chatId)}/images/${turnIndex}/${index}`,{headers:authHeaders()});
        if(!response.ok)throw new Error('Saved image is unavailable.');return response.blob();
      }});
  };
}
function wikipediaSelectionActions(host,options,onSelect){
  if(!Array.isArray(options)||!options.length)return;
  const panel=document.createElement('section');panel.className='wikipedia-selection-options';
  const heading=document.createElement('strong');heading.textContent='Choose a Wikipedia article to continue';panel.append(heading);
  for(const option of options){
    const button=document.createElement('button');button.type='button';button.className='wikipedia-selection-option';
    const title=document.createElement('strong');title.textContent=option.title;
    button.append(title);
    if(option.snippet){const snippet=document.createElement('span');snippet.textContent=option.snippet;button.append(snippet);}
    button.onclick=()=>{
      if(state.busy)return;
      panel.querySelectorAll('button').forEach(item=>{item.disabled=true;});
      onSelect(option);
    };
    panel.append(button);
  }
  host.append(panel);
}
function cancelEditing(clearPrompt=true){
  state.editing=null;$('edit-status').classList.add('hidden');
  if(clearPrompt)$('prompt').value='';updateComposer();
}
$('cancel-edit').onclick=()=>{cancelEditing();$('prompt').focus();};
function beginEditing(turn,turnIndex,chatId){
  if(state.busy||state.deletingChats||state.chat!==chatId)return;
  clearAttachments();state.editing={turnIndex,remote_host:turn.remote_host,retryKey:turn.retry_key,attachments:turn.attachments||[]};
  $('prompt').value=turn.instruction;$('edit-status').classList.remove('hidden');updateComposer();$('prompt').focus();
  $('prompt').setSelectionRange($('prompt').value.length,$('prompt').value.length);
}

function attemptGroups(turns) {
  const roots=[];
  const byRoot=new Map();
  turns.forEach((turn,index)=>{
    let root=index,seen=new Set();
    while(Number.isInteger(turns[root]?.retry_of?.turn_index)&&turns[root].retry_of.turn_index>=0
          &&turns[root].retry_of.turn_index<turns.length&&!seen.has(root)){
      seen.add(root);root=turns[root].retry_of.turn_index;
    }
    if(!byRoot.has(root)){byRoot.set(root,[]);roots.push(root);}
    byRoot.get(root).push({turn,index});
  });
  return roots.map(root=>byRoot.get(root));
}

function diagnosticReference(id) {
  return id ? ` Diagnostic trace: ${id}.jsonl.` : '';
}

function renderStoredAttempt(group,selected,chat,id,host) {
  if(answerPlayback&&host.contains(answerPlayback.button))stopAnswerPlayback();
  host.replaceChildren();
  const {turn,index:turnIndex}=group[selected];
  const user=message('user',turn.instruction,turn.wikipedia_selection
    ?`Selected Wikipedia article: ${turn.wikipedia_selection.title}`:'You',host);
  savedImages(user.parentElement,turn.attachments,async imageIndex=>{
    const response=await fetch(`/api/chats/${encodeURIComponent(id)}/images/${turnIndex}/${imageIndex}`,{headers:authHeaders()});
    if(!response.ok)throw new Error('Saved image is unavailable.');return response.blob();
  });
  const edit=document.createElement('button');edit.type='button';edit.className='user-edit';edit.textContent='Edit';
  edit.onclick=()=>beginEditing(turn,turnIndex,id);
  const userActions=messageCopyActions(user,'user');userActions.insertBefore(edit,userActions.lastChild);
  if(turn.thinking)thinkingMessage(turn.thinking,false,host);
  const answer=message('assistant',turn.answer,'Assistant',host);
  answerActions(answer,persistedRetry(turn,turnIndex,id));
  if(turn.stop_reason==='selection_required'){
    wikipediaSelectionActions(answer.parentElement,turn.selection_options,
      option=>persistedRetry(turn,turnIndex,id)(option));
  }
  if(turn.remote_host)message('tool',(turn.tool_trace||[]).map(remoteResult).join('\n')||'No confirmed steps',`Remote Agent · ${turn.remote_host}`,host);
  else if(turn.tool_trace?.length)message('tool',turn.tool_trace.map(t=>`${t.tool}: ${t.status}`).join('\n'),'Tool history',host);
  for(const entry of turn.tool_trace||[]){
    if(entry.page_check){
      const check=entry.page_check;
      message('tool',`${check.site||'Page'} / ${check.path||''} at ${check.viewport_width||'?'}px: ${check.checks_passed?'checks passed':'issues found'}\n${JSON.stringify(check,null,2)}`,'Page check',host);
    }
    const result=entry.workspace;if(!result)continue;
    const summary=`${result.operation||'Workspace'} ${result.path||''}: ${result.ok?'OK':result.message||'Failed'}`;
    message('tool',summary+(result.diff?'\n'+result.diff:'')+(result.diff_truncated?'\nDiff preview truncated.':''),'Workspace',host);
  }
  if(turn.success===false)message('tool',`${turn.error||'This run was interrupted or unsuccessful.'} Retry is available.${diagnosticReference(turn.diagnostic_id)}`,'Attempt did not finish',host);
  else message('metrics',`${turn.model||chat.model}${processorMetric(turn)} · ${turn.elapsed_seconds||0}s · input ${turn.prompt_tokens||0} · generated ${turn.generated_tokens||0}${workspaceMetric(turn)}`,'Metrics',host);
  if(group.length>1){
    const nav=document.createElement('div');nav.className='attempt-nav';nav.setAttribute('aria-label','Answer attempts');
    const previous=document.createElement('button');previous.type='button';previous.textContent='‹';previous.title='Previous attempt';previous.disabled=selected===0;
    const count=document.createElement('span');count.textContent=`${selected+1} / ${group.length} attempts`;
    const next=document.createElement('button');next.type='button';next.textContent='›';next.title='Next attempt';next.disabled=selected===group.length-1;
    const branch=document.createElement('button');branch.type='button';branch.className='attempt-branch';
    branch.textContent=turn.active_branch?'Active branch':'Continue from here';branch.disabled=!!turn.active_branch;
    branch.title=turn.active_branch?'New messages already continue from this attempt':'Use this attempt as context for future messages';
    const remove=document.createElement('button');remove.type='button';remove.className='attempt-delete';remove.textContent='×';
    remove.title='Delete this retry attempt';remove.setAttribute('aria-label',`Delete attempt ${selected+1} of ${group.length}`);
    previous.onclick=()=>renderStoredAttempt(group,selected-1,chat,id,host);
    next.onclick=()=>renderStoredAttempt(group,selected+1,chat,id,host);
    branch.onclick=async()=>{
      if(state.busy||state.deletingChats||state.chat!==id)return;
      branch.disabled=true;state.busy=true;updateComposer();
      try{
        await api(`/api/chats/${encodeURIComponent(id)}/branch`,{method:'PATCH',body:JSON.stringify({turn_index:turnIndex,retry_key:turn.retry_key})});
        await openChat(id,false);await loadChats();
      }catch(err){state.busy=false;branch.disabled=false;modelStatus.textContent=err.message;updateComposer();}
    };
    remove.onclick=async()=>{
      if(state.busy||state.deletingChats||state.chat!==id||!confirm(`Delete attempt ${selected+1} of ${group.length}? This cannot be undone.`))return;
      previous.disabled=next.disabled=remove.disabled=true;state.busy=true;updateComposer();
      try{
        await api(`/api/chats/${encodeURIComponent(id)}/attempts/${turnIndex}`,{method:'DELETE',body:JSON.stringify({retry_key:turn.retry_key})});
        await openChat(id,false);await loadChats();
      }catch(err){state.busy=false;modelStatus.textContent=err.message;updateComposer();}
    };
    nav.append(previous,count,next,branch,remove);host.append(nav);
  }
}

async function connect() {
  const config = await api('/api/config');
  $('processor-form').hidden=!config.processor_mode;
  if(!config.processor_mode){
    $('device').value='cpu';
    $('device').querySelector('[value="auto"]').disabled=true;
  }
  $('compare-faces').classList.toggle('hidden',config.face_compare_available!==true);
  const voiceSelect=$('setting-speech-voice');
  const voices=Object.entries(config.speech_voices||{});
  state.speechAvailable=!!voiceSelect&&voices.length>0;
  if(voiceSelect){
    $('speech-voice-setting').classList.toggle('hidden',!state.speechAvailable);
    voiceSelect.replaceChildren(new Option('Auto','auto'),...voices.map(([id,label])=>new Option(label,id)));
    const savedVoice=localStorage.getItem('ollamaSpeechVoice');
    voiceSelect.value=voices.some(([id])=>id===savedVoice)?savedVoice:'auto';
    voiceSelect.onchange=()=>localStorage.setItem('ollamaSpeechVoice',voiceSelect.value);
  }
  state.remoteHost=config.remote_host;
  remoteLabel.classList.toggle('hidden',!state.remoteHost);
  $('remote-host').textContent=state.remoteHost||'';
  state.codingAvailable=!!config.coding_workspace;
  state.toolsDisableAvailable=config.tools_disable_available===true;
  state.rawModeAvailable=config.raw_mode_available===true;
  rawControl.classList.toggle('hidden',!state.rawModeAvailable);
  if(!state.codingAvailable)$('coding-mode').checked=false;
  $('model').replaceChildren(...config.models.map(name => { const o=document.createElement('option'); o.value=o.textContent=name; return o; }));
  if (!config.models.length) { const o=document.createElement('option'); o.value=o.textContent=config.default_model; $('model').append(o); }
  const available=[...$('model').options].map(option=>option.value);
  if(available.includes(state.lastModel))$('model').value=state.lastModel;
  else {state.lastModel=$('model').value;localStorage.setItem('ollamaLastModel',state.lastModel);}
  $('think').value=state.lastThinking;
  state.contextLimit=config.default_context_tokens||16384; updateContext();
  $('auth').classList.add('hidden'); await loadChats();refreshBenchmark();
  await refreshModelLoadStatus();
  if(systemMonitor.open)resumeSystemPolling();
}

function updateHistorySelection() {
  const total=state.historyChats.length, selected=state.selectedChats.size;
  $('select-chats').textContent=state.selectingChats?'Done':'Select';
  $('select-chats').setAttribute('aria-pressed',String(state.selectingChats));
  $('select-chats').disabled=state.deletingChats;
  $('new-chat').disabled=mobileNewChat.disabled=state.deletingChats;
  $('history-selection').classList.toggle('hidden',!state.selectingChats);
  $('selected-chat-count').textContent=`${selected} selected`;
  $('select-all-chats').checked=total>0&&selected===total;
  $('select-all-chats').indeterminate=selected>0&&selected<total;
  $('select-all-chats').disabled=state.deletingChats||!total;
  $('delete-selected-chats').disabled=state.deletingChats||!selected;
  $('delete-all-chats').disabled=state.deletingChats||!total;
  document.querySelectorAll('.chat-selection-checkbox').forEach(box=>box.disabled=state.deletingChats);
}
function renderChatList() {
  $('chat-list').replaceChildren();
  document.querySelector('.brand').textContent=`Ollama Chat · ${state.historyChats.length} chats`;
  state.historyChats.forEach(chat=>{
    const row=document.createElement(state.selectingChats?'label':'button');
    row.className=`chat-item ${state.chat===chat.id?'active':''} ${state.selectingChats?'selection-item':''} ${state.selectedChats.has(chat.id)?'checked':''}`;
    row.title=`${chat.id}\nUpdated: ${chat.updated_at}\n${chat.turns} turns · ${chat.model}`;
    if(state.selectingChats){
      const box=document.createElement('input');box.type='checkbox';box.className='chat-selection-checkbox';box.checked=state.selectedChats.has(chat.id);
      box.setAttribute('aria-label',`Select ${chat.title||chat.id}`);
      box.onchange=()=>{if(box.checked)state.selectedChats.add(chat.id);else state.selectedChats.delete(chat.id);row.classList.toggle('checked',box.checked);updateHistorySelection();};
      row.append(box);
    } else {row.type='button';row.onclick=()=>openChat(chat.id).catch(err=>{$('history-status').textContent=err.message;});}
    const content=document.createElement('span');content.className='chat-item-content';content.textContent=chat.title||chat.id;
    const small=document.createElement('small');
    const updated=chat.updated_at&&chat.updated_at!=='?'?new Date(chat.updated_at).toLocaleString():'';
    small.textContent=`${chat.queued?'Queued · ':chat.generating?'Generating · ':''}${chat.turns} turns · ${chat.model}${updated?` · ${updated}`:''}`;
    content.append(small);row.append(content);$('chat-list').append(row);
  });
  updateHistorySelection();updateBackgroundGeneration();
}
async function loadChats(selectId) {
  const { chats } = await api('/api/chats');
  state.historyChats=chats;
  const present=new Set(chats.map(chat=>chat.id));
  state.selectedChats=new Set([...state.selectedChats].filter(id=>present.has(id)));
  if(state.chat&&!present.has(state.chat)&&!state.busy)clearCurrentChat();
  renderChatList();
  const current=chats.find(chat=>chat.id===state.chat);
  if(current)$('chat-title').textContent=current.title||current.id;
  if(current&&!current.dialogue)$('chat-meta').textContent=`${current.turns} turns`;
  if(selectId) await openChat(selectId,false);
  else if(!state.chat&&chats.length&&!state.selectingChats){
    const remembered=localStorage.getItem('ollamaLastChat');
    await openChat(chats.some(chat=>chat.id===remembered)?remembered:chats[0].id,false);
  }
}
function clearCurrentChat() {
  clearTaskResults();
  stopAnswerPlayback();
  setDialogueView(false);
  state.modelSaving=false;modelStatus.textContent='';preloadStatus.textContent='';
  rawMode.checked=false;
  state.chat=null;state.historyMedia=[];state.capabilities=null;$('coding-mode').checked=false;$('enable-router').checked=false;$('disable-tools').checked=false;cancelEditing(false);
  closeImageViewer();clearAttachments();imageError('');
  $('messages').replaceChildren();$('prompt').value='';$('prompt').disabled=true;
  $('delete-chat').disabled=true;$('chat-title').textContent='Select or create a chat';$('chat-meta').textContent='';
  state.contextLimit=16384;updateContext();updateComposer();
  showGenerationSettings(state.lastGenerationSettings);
  localStorage.removeItem('ollamaLastChat');
}
$('select-chats').onclick=()=>{
  state.selectingChats=!state.selectingChats;state.selectedChats.clear();$('history-status').textContent='';renderChatList();
};
$('select-all-chats').onchange=e=>{state.selectedChats=e.target.checked?new Set(state.historyChats.map(chat=>chat.id)):new Set();renderChatList();};
async function deleteHistoryChats(all=false) {
  if(state.deletingChats)return;
  let ids;
  try{
    if(all){await loadChats();ids=state.historyChats.map(chat=>chat.id);}
    else ids=[...state.selectedChats];
    if(!ids.length)return;
    if(state.busy&&ids.includes(state.chat)){$('history-status').textContent='Stop the active generation before deleting this chat.';return;}
    const question=all?`Delete ALL ${ids.length} chat${ids.length===1?'':'s'} and their saved images? This cannot be undone.`:
      `Delete ${ids.length} selected chat${ids.length===1?'':'s'} and their saved images? This cannot be undone.`;
    if(!confirm(question))return;
    state.deletingChats=true;updateHistorySelection();updateComposer();$('history-status').textContent='Deleting chats…';
    const result={deleted:[],missing:[],failed:[]};
    for(let offset=0;offset<ids.length;offset+=500){
      const batch=await api('/api/chats/delete',{method:'POST',body:JSON.stringify({ids:ids.slice(offset,offset+500)})});
      result.deleted.push(...batch.deleted);result.missing.push(...batch.missing);result.failed.push(...batch.failed);
    }
    const removed=new Set([...result.deleted,...result.missing]);
    removed.forEach(id=>state.selectedChats.delete(id));
    if(removed.has(state.chat))clearCurrentChat();
    await loadChats();
    $('history-status').textContent=`Deleted ${result.deleted.length} chat${result.deleted.length===1?'':'s'}.`+
      (result.missing.length?` ${result.missing.length} already removed.`:'')+
      (result.failed.length?'\n'+result.failed.map(failure=>`${failure.id}: ${failure.error}`).join('\n'):'');
  }catch(err){
    const failure=`Deletion failed: ${err.message}.`;
    $('history-status').textContent=failure+' Refreshing history…';
    try{await loadChats();$('history-status').textContent=failure+' Remaining chats are shown below; you can retry.';}
    catch(refreshError){$('history-status').textContent=failure+' Could not refresh history. Reload the page before retrying.';}
  }
  finally{state.deletingChats=false;updateHistorySelection();updateComposer();}
}
$('delete-selected-chats').onclick=()=>deleteHistoryChats(false);
$('delete-all-chats').onclick=()=>deleteHistoryChats(true);

async function openChat(id, refreshList=true, retryViewport=null) {
  if(state.deletingChats)return;
  stopAnswerPlayback();
  cancelRecording();
  const epoch=++state.viewEpoch;
  state.modelSaving=false;modelStatus.textContent='';preloadStatus.textContent='';
  cancelEditing(false);
  state.streamReader?.cancel().catch(()=>{});state.streamReader=null;
  state.busy=true;state.generating=false;state.contextDecision=null;
  $('context-dialog').classList.add('hidden');$('model').disabled=false;
  updateComposer();
  let chat;
  try{chat=await api(`/api/chats/${encodeURIComponent(id)}`);}
  catch(err){if(epoch===state.viewEpoch){state.busy=false;updateComposer();}throw err;}
  if(epoch!==state.viewEpoch)return;
  clearAttachments();imageError(''); state.chat=id;
  clearTaskResults();
  setHistoryMenu(false);
  localStorage.setItem('ollamaLastChat',id);
  setDialogueView(Boolean(chat.dialogue));
  if(chat.dialogue){
    openDialogue(chat,epoch);
    if(refreshList)await loadChats();
    return;
  }
  localStorage.setItem('ollamaLastHumanChat',id);
  refreshTaskResults();
  const groups=attemptGroups(chat.turns),extraAttempts=chat.turns.length-groups.length;
  $('chat-title').textContent=chat.title||id;
  $('chat-meta').textContent=`${groups.length} turns${extraAttempts?` · ${extraAttempts} earlier attempt${extraAttempts===1?'':'s'}`:''}`;
  state.contextLimit=chat.context_tokens||16384; updateContext(chat.context_usage);
  $('remote-mode').checked=!!chat.generation?.remote_host;
  $('coding-mode').checked=!!chat.coding_mode;
  $('enable-router').checked=!chat.router_disabled;
  rawMode.checked=state.rawModeAvailable&&!!chat.raw_mode;
  $('disable-tools').checked=rawMode.checked||!!chat.tools_disabled;
  showGenerationSettings(chat.generation_settings);
  state.toolIterationsExplicit=chat.tool_iterations_explicit===true;
  if(!chat.generation)applyCodingRoundDefault();
  state.historyMedia=chat.turns.filter(turn=>turn.active_branch&&turn.success!==false).flatMap(turn=>turn.attachments||[]);
  $('model').value=chat.model;state.savedModel=chat.model; $('messages').replaceChildren();
  state.savedThinking=typeof chat.thinking==='string'?chat.thinking:'auto';
  let retryAnchor=null;
  groups.forEach(group=>{
    const host=document.createElement('section');host.className='attempt-group';$('messages').append(host);
    renderStoredAttempt(group,group.length-1,chat,id,host);
    if(retryViewport&&group.at(-1).index===retryViewport.turnIndex){
      retryAnchor=host.querySelector('.message.assistant');
    }
  });
  if(retryViewport)restoreMessageViewport(retryViewport,retryAnchor);
  else scrollToLatest();
  $('prompt').disabled=$('delete-chat').disabled=false; await refreshCapabilities();
  if(epoch!==state.viewEpoch)return;
  state.busy=false;updateComposer();
  if(chat.generation){
    $('model').value=chat.generation.model;
    generateTurn({...chat.generation,resume:chat.generation.id,consumeDraft:false});
  }
  if(refreshList) await loadChats();
}

function setDialogueView(enabled) {
  state.dialogue=enabled;
  modelControl.classList.toggle('hidden',enabled);
  loadModel.classList.toggle('hidden',enabled);
  $('prompt-form').classList.toggle('hidden',enabled);
  $('dialogue-controls').classList.toggle('hidden',!enabled);
}

function openDialogue(chat,epoch) {
  $('messages').replaceChildren();
  $('chat-title').textContent=chat.title;
  $('chat-meta').textContent=chat.dialogue.speakers.map(speaker=>speaker.model).join(' · ');
  state.busy=Boolean(chat.generation);
  state.generating=state.busy;
  $('delete-chat').disabled=state.busy;
  $('stop-dialogue').disabled=false;
  $('stop-dialogue').classList.toggle('hidden',!state.busy);
  $('exit-dialogue').disabled=false;
  const showTurn=(index,text='')=>{
    const speaker=chat.dialogue.speakers[index];
    return message(index===0?'user':'assistant',text,`${speaker.name} · ${speaker.model}`);
  };
  const showStatus=(status,error)=>{
    $('dialogue-status').textContent=error||({
      complete:'Dialogue complete', stopped:'Dialogue stopped',
      failed:'Dialogue failed', interrupted:'Dialogue interrupted by server shutdown',
      running:'Waiting for the first speaker'
    })[status];
  };
  showStatus(chat.dialogue_status,chat.dialogue_error);
  if(chat.dialogue.situation)message('tool',chat.dialogue.situation,'Shared situation');
  if(chat.generation){
    streamDialogue(chat,epoch,showTurn,showStatus);
  }else{
    chat.turns.forEach(turn=>showTurn(turn.speaker,turn.answer));
  }
  scrollToLatest();
  renderChatList();
}

async function streamDialogue(chat,epoch,showTurn,showStatus) {
  const path=`/api/chats/${encodeURIComponent(chat.id)}/generation/${encodeURIComponent(chat.generation.id)}`;
  let cursor=0, reply=null, terminal=false, failure;
  for(let attempt=0;attempt<4&&!terminal&&epoch===state.viewEpoch;attempt++){
    let reader, timer;
    try{
      const response=await fetch(`${path}?after=${cursor}`,{headers:authHeaders()});
      if(epoch!==state.viewEpoch){await response.body?.cancel();return;}
      if(response.status===404){await openChat(chat.id);return;}
      if(!response.ok)throw new Error(`Could not read dialogue (HTTP ${response.status}).`);
      reader=response.body.getReader();
      state.streamReader=reader;
      const decoder=new TextDecoder();
      let buffer='';
      while(!terminal){
        timer=setTimeout(()=>reader.cancel().catch(()=>{}),45000);
        const {value,done}=await reader.read();
        clearTimeout(timer);
        if(epoch!==state.viewEpoch)return;
        if(done)throw new Error('Connection to the dialogue was lost. Reopen it to reconnect.');
        buffer+=decoder.decode(value,{stream:true});
        const lines=buffer.split('\n');
        buffer=lines.pop();
        for(const line of lines){
          if(!line)continue;
          const event=JSON.parse(line);
          if(!event.id||event.id<=cursor)continue;
          if(event.type==='dialogue_turn'){
            reply=showTurn(event.data.speaker);
            if(!$('stop-dialogue').disabled)$('dialogue-status').textContent=
              `${chat.dialogue.speakers[event.data.speaker].name} is responding`;
          }else if(event.type==='dialogue_content'){
            updateMessages(()=>{reply.textContent+=event.data;});
          }else if(event.type==='dialogue_done'){
            terminal=true;
            showStatus(event.data.status,event.data.error);
          }
          cursor=event.id;
        }
      }
    }catch(err){
      failure=err;
    }finally{
      clearTimeout(timer);
      await reader?.cancel().catch(()=>{});
    }
  }
  if(epoch!==state.viewEpoch)return;
  state.streamReader=null;
  if(!terminal){
    $('dialogue-status').textContent=failure.message;
    return;
  }
  state.busy=false;
  state.generating=false;
  $('delete-chat').disabled=false;
  $('stop-dialogue').classList.add('hidden');
  loadChats().catch(err=>{$('history-status').textContent=err.message;});
}

async function stopDialogue(id) {
  const response=await fetch(`/api/chats/${encodeURIComponent(id)}/cancel`,{
    method:'POST',headers:authHeaders(),body:'{}'
  });
  if(!response.ok && response.status!==404){
    throw new Error((await response.json()).error||'Could not stop the dialogue.');
  }
}

$('stop-dialogue').onclick=async()=>{
  const epoch=state.viewEpoch;
  $('stop-dialogue').disabled=true;
  $('dialogue-status').textContent='Stopping dialogue…';
  try{await stopDialogue(state.chat);}
  catch(err){
    if(epoch!==state.viewEpoch)return;
    $('stop-dialogue').disabled=false;
    $('dialogue-status').textContent=err.message;
  }
};

$('exit-dialogue').onclick=async()=>{
  const epoch=state.viewEpoch;
  $('exit-dialogue').disabled=true;
  try{
    if(state.busy)await stopDialogue(state.chat);
    if(epoch!==state.viewEpoch)return;
    const previous=localStorage.getItem('ollamaLastHumanChat');
    const chats=state.historyChats.filter(chat=>!chat.dialogue);
    const target=chats.find(chat=>chat.id===previous)||chats[0];
    if(target){
      await openChat(target.id);
    }else{
      ++state.viewEpoch;
      state.streamReader?.cancel().catch(()=>{});
      state.streamReader=null;
      state.busy=false;
      state.generating=false;
      clearCurrentChat();
      renderChatList();
    }
  }catch(err){
    if(state.dialogue){
      $('dialogue-status').textContent=err.message;
      $('exit-dialogue').disabled=false;
    }
  }
};

$('new-dialogue').onclick=()=>{
  if(state.deletingChats)return;
  for(const side of ['a','b']){
    const select=$(`dialogue-model-${side}`);
    const selected=select.value||$('model').value;
    select.replaceChildren(...[...$('model').options].map(option=>option.cloneNode(true)));
    if([...select.options].some(option=>option.value===selected))select.value=selected;
  }
  $('dialogue-setup-error').textContent='';
  $('dialogue-setup').showModal();
};
$('dialogue-close').onclick=()=>$('dialogue-setup').close();
$('dialogue-setup').addEventListener('cancel',event=>{
  if($('dialogue-start').disabled)event.preventDefault();
});
$('dialogue-form').onsubmit=async event=>{
  event.preventDefault();
  $('dialogue-start').disabled=$('dialogue-close').disabled=true;
  $('dialogue-setup-error').textContent='';
  const speakers=['a','b'].map(side=>({
    model:$(`dialogue-model-${side}`).value,
    name:$(`dialogue-name-${side}`).value,
    instructions:$(`dialogue-instructions-${side}`).value
  }));
  try{
    const {id}=await api('/api/dialogues',{method:'POST',body:JSON.stringify({
      speakers, situation:$('dialogue-situation').value, first:$('dialogue-first').value,
      max_turns:Number($('dialogue-max-turns').value)
    })});
    $('dialogue-setup').close();
    await loadChats(id);
  }catch(err){
    ($('dialogue-setup').open?$('dialogue-setup-error'):$('history-status')).textContent=err.message;
  }finally{
    $('dialogue-start').disabled=$('dialogue-close').disabled=false;
  }
};

$('auth-form').onsubmit=async e => { e.preventDefault(); state.token=$('token').value.trim(); localStorage.setItem('ollamaToken',state.token);
  try { $('auth-error').textContent=''; await connect(); } catch(err) { $('auth-error').textContent=err.message; } };
$('logout').onclick=()=>{ localStorage.removeItem('ollamaToken'); state.token=''; $('auth').classList.remove('hidden'); };
$('new-chat').onclick=mobileNewChat.onclick=async()=>{ const id=prompt('Chat name (letters, numbers, . _ -), or leave blank for automatic:',''); if(id===null)return;
  const available=[...$('model').options].map(option=>option.value);
  const model=available.includes(state.lastModel)?state.lastModel:$('model').value;
  const supported=['auto',...(state.thinkingOptions?.values||[])];
  const thinking=supported.includes(state.lastThinking)?state.lastThinking:'auto';
  try { const c=await api('/api/chats',{method:'POST',body:JSON.stringify({id:id||undefined,model,thinking,generation_settings:state.lastGenerationSettings,tool_iterations_explicit:state.toolIterationsExplicit})}); await loadChats(c.id); } catch(e){alert(e.message);} };
$('delete-chat').onclick=async()=>{
  if(!state.chat||state.busy||state.deletingChats||!confirm(`Delete ${state.chat} and its saved images? This cannot be undone.`))return;
  try{await api(`/api/chats/${encodeURIComponent(state.chat)}`,{method:'DELETE'});clearCurrentChat();await loadChats();}
  catch(err){$('history-status').textContent=err.message;}
};

$('stop').onclick=async()=>{
  if(!state.busy||!state.chat)return;
  $('stop').disabled=true;
  try { await api(`/api/chats/${encodeURIComponent(state.chat)}/cancel`,{method:'POST',body:'{}'});
    state.stopGeneration?.(); }
  catch(err) { message('tool',err.message,'Stop'); }
};

function remoteResult(t){
  return `${t.step}. ${t.tool} · ${t.status}${t.code==null?'':' · exit '+t.code}${t.seconds==null?'':' · '+t.seconds+'s'}${t.truncated?' · output truncated':''}`;
}
async function generateTurn(options) {
  if(audioRecording||!state.chat||state.busy||state.modelSaving||state.benchmarkRunning||state.deletingChats)return;
  const {text,images=[],previews=[],retry=null,consumeDraft=false,resume=null}=options;
  if(resume)$('device').value=options.device||'cpu';
  if(resume||retry||options.isRetry){
    $('coding-mode').checked=!!options.coding_mode;
    // Retry uses the control's current value so the user can compare an answer
    // with and without the router. A resumed in-flight request restores the
    // value that request actually started with.
    if(resume){
      $('enable-router').checked=!options.router_disabled;
      rawMode.checked=state.rawModeAvailable&&!!options.raw_mode;
      $('disable-tools').checked=rawMode.checked||!!options.tools_disabled;
    }
  }
  const remoteHost=options.remote_host||(!retry&&!resume&&$('remote-mode').checked?state.remoteHost:null);
  const remoteSteps=!state.toolIterationsExplicit&&Number($('setting-tool-iterations').value)===4?12:Number($('setting-tool-iterations').value);
  if(remoteHost&&!resume){
    if(state.remoteHost!==remoteHost||$('disable-tools').checked||images.length||previews.length||text.startsWith('/')){
      alert('Remote Agent needs the configured local host, tools enabled and a text task without attachments.');return;
    }
    if(!options.submission&&!confirm(`Allow this task on ${remoteHost}?\n\nThe model may run scripts and change or delete any workspace file. Only this request is sent. Output may appear in the saved answer.\n\nOffline · ${remoteSteps} steps · 5 min per command · 30 min total · 2 CPUs · 2 GiB RAM · 5 GiB disk · 128 processes\n\n${text}`))return;
  }
  $('stop').textContent=remoteHost?'Stop Agent':'Stop';
  const remoteJobs=new Map();
  const requestCodingMode=!remoteHost&&$('coding-mode').checked;
  const requestRouterDisabled=!$('enable-router').checked;
  const selectedWikipediaArticle=retry?.wikipedia_selection;
  const requestToolsDisabled=selectedWikipediaArticle?false:$('disable-tools').checked;
  const requestRawMode=selectedWikipediaArticle?false:rawMode.checked;
  state.lastModel=$('model').value;localStorage.setItem('ollamaLastModel',state.lastModel);
  const epoch=state.viewEpoch;
  const chatId=state.chat,draft=consumeDraft?$('prompt').value.trim():null;
  const imageLoader=options.imageLoader|| (async index=>{
    const response=await fetch(`data:${previews[index].mime_type||'image/jpeg'};base64,${previews[index].data}`);return response.blob();
  });
  let saved=false,completedSuccessfully=false,savedReference=null,thought=null,answer=null,actions=null,processor=null;
  let selectionOptionsToShow=null;
  let generationId=resume,lastEvent=0,terminal=false,streamTimer=null,completionChimed=false;
  let submission=options.submission, submissionUnconfirmed=false;
  state.busy=true;state.generating=true;$('delete-chat').disabled=true;$('stop').disabled=false;$('stop').classList.remove('hidden');
  if(consumeDraft)$('prompt').value='';
  const user=message('user',text,options.selectionLabel||
    (options.isEdit?'Edited prompt':retry||options.isRetry?'Retry':'You'));
  savedImages(user.parentElement,previews,imageLoader);
  const userActions=messageCopyActions(user,'user');
  updateComposer();$('model').disabled=true;
  const streamStatus=message('tool',previews.length?'Processing attachments… Waiting for model output.':'Waiting for model output…','Generation status');
  const statusStarted=performance.now();
  let statusPhase={title:'Preparing request',detail:`${$('model').value} · ${$('device').value.toUpperCase()}`,key:'prepare',started:statusStarted,promptWait:false};
  let currentRound=null;
  let kvCacheDetail='KV cache: checking after this model call';
  const durationLabel=milliseconds=>{
    const seconds=Math.max(0,Math.floor(milliseconds/1000));
    if(seconds<60)return `${seconds}s`;
    const minutes=Math.floor(seconds/60),remaining=seconds%60;
    return `${minutes}m ${String(remaining).padStart(2,'0')}s`;
  };
  const renderStreamStatus=()=>{
    const now=performance.now(),total=durationLabel(now-statusStarted),phase=durationLabel(now-statusPhase.started);
    const timing=now-statusPhase.started>=10000?`${phase} in this step · ${total} total`:`${total} elapsed`;
    const waiting=statusPhase.promptWait&&now-statusPhase.started>=15000
      ?'No output tokens yet; Ollama is still processing the input, not running a workspace tool.' : '';
    updateMessages(()=>{
      streamStatus.textContent=statusPhase.title+'\n'+[statusPhase.detail,processor?processorMetric(processor).slice(3):'',statusPhase.key==='queued'?'':kvCacheDetail,waiting,timing].filter(Boolean).join(' · ');
    });
  };
  const setStreamStatus=(title,detail='',key=title,promptWait=false)=>{
    if(statusPhase.key!==key)statusPhase={title,detail,key,started:performance.now(),promptWait};
    else {statusPhase.title=title;statusPhase.detail=detail;statusPhase.promptWait=promptWait;}
    renderStreamStatus();
  };
  const roundLabel=data=>Number.isInteger(data.round)?`Round ${data.round}${Number.isInteger(data.max_rounds)?` of ${data.max_rounds}`:''}`:'';
  const toolLabel=name=>({workspace_files:'workspace',page_check:'browser check',wikipedia_search:'Wikipedia',weather_forecast:'weather service',calculator:'calculator',get_current_datetime:'date and time',ham_radio_reference:'ham radio reference',schedule_task:'task scheduling'}[name]||name||'tool');
  renderStreamStatus();
  scrollToLatest();
  const statusTimer=setInterval(renderStreamStatus,1000);
  let stopRequested=false;
  const requestStreamStop=()=>{
    stopRequested=true;
    setStreamStatus('Stopping generation','Waiting for the current model or tool operation to acknowledge cancellation.','stopping');
    state.streamReader?.cancel().catch(()=>{});
  };
  state.stopGeneration=requestStreamStop;
  const retryThis=()=>{
    const unchangedDraft=consumeDraft&&$('prompt').value.trim()===draft&&state.attachments.length===previews.length
      &&previews.every((item,index)=>state.attachments[index]?.data===item.data);
    if(submissionUnconfirmed){
      generateTurn({...options,submission,consumeDraft:unchangedDraft});
      return;
    }
    if(savedReference)persistedRetry({instruction:text,remote_host:remoteHost,attachments:previews,coding_mode:requestCodingMode,router_disabled:requestRouterDisabled,retry_key:savedReference.retry_key},savedReference.turn_index,chatId)();
    else {
      generateTurn({...options,coding_mode:requestCodingMode,router_disabled:requestRouterDisabled,resume:null,images:images.length?images:previews.map(({data,name,source_url})=>({data,name,source_url})),consumeDraft:!!unchangedDraft,isRetry:true});
    }
  };
  function ensureAnswer(){
    if(!answer)updateMessages(()=>{
      answer=message('assistant','','Assistant');actions=answerActions(answer,retryThis,true);
    });
    return answer;
  }
  try {
    if(!resume)applyCodingRoundDefault();
    const requestGenerationSettings=readGenerationSettings();state.lastGenerationSettings=requestGenerationSettings;
    localStorage.setItem('ollamaLastGenerationSettings',JSON.stringify(requestGenerationSettings));
    const payload={...(retry||{message:text,images}),model:$('model').value,device:$('device').value,coding_mode:requestCodingMode,router_disabled:requestRouterDisabled,tools_disabled:requestToolsDisabled,context_tokens:state.contextLimit,
                   think:$('think').value,generation_settings:requestGenerationSettings,tool_iterations_explicit:state.toolIterationsExplicit};
    if(remoteHost){
      payload.remote_host=remoteHost;payload.remote_approved=true;
      payload.generation_settings={...requestGenerationSettings,max_tool_iterations:remoteSteps};
    }
    if(state.rawModeAvailable)payload.raw_mode=requestRawMode;
    const chatPath=`/api/chats/${encodeURIComponent(chatId)}`;
    let response;
    if(resume){
      response=await fetch(`${chatPath}/generation/${encodeURIComponent(resume)}`,{headers:authHeaders()});
    }else{
      // getRandomValues is also available on the local HTTP deployment.
      submission ||= {key:Array.from(crypto.getRandomValues(new Uint8Array(16)),
        byte=>byte.toString(16).padStart(2,'0')).join(''),body:JSON.stringify(payload)};
      submissionUnconfirmed=true;
      for(let attempt=0;;attempt++){
        try{
          response=await fetch(`${chatPath}/messages`,{method:'POST',
            headers:{...authHeaders(),'Idempotency-Key':submission.key},body:submission.body});
          break;
        }catch(error){
          if(epoch!==state.viewEpoch||stopRequested||attempt>=2)throw error;
          setStreamStatus('Reconnecting to submission','Recovering the original send.','submission-reconnect');
          await new Promise(resolve=>setTimeout(resolve,500*(attempt+1)));
          if(epoch!==state.viewEpoch||stopRequested)throw error;
        }
      }
    }
    if(epoch!==state.viewEpoch){await response.body?.cancel();return;}
    if(!response.ok){
      const error=await response.json();
      if(error.code==='generation_replay_unavailable'){
        await openChat(chatId,false);
        return;
      }
      submissionUnconfirmed=response.status>=500;
      throw new Error(error.error||`HTTP ${response.status}`);
    }
    submissionUnconfirmed=false;
    generationId=response.headers.get('X-Generation-ID')||generationId;
    function handle(ev){
      if(epoch!==state.viewEpoch)return;
      if(ev.id){if(ev.id<=lastEvent)return;lastEvent=ev.id;}
      if(['done','cancelled','error'].includes(ev.type))terminal=true;
      if(['done','cancelled','error'].includes(ev.type)&&ev.data.persisted){
        saved=true;savedReference=ev.data;
      }
      if(ev.type==='remote_clear_content'){
        if(answer){answer.parentElement.remove();answer=null;actions=null;}
      }
      else if(ev.type==='remote_connect')setStreamStatus('Connecting to '+ev.data.host,'Checking sandbox and taking a workspace snapshot','remote-connect');
      else if(ev.type==='remote_ready')setStreamStatus('Remote workspace ready',remoteHost,'remote-ready');
      else if(ev.type==='remote_start'){
        const d=ev.data;
        setStreamStatus(`Step ${d.round} of ${d.limit} · ${d.tool}`,remoteHost,'remote-'+d.step);
        const box=document.createElement('details'),summary=document.createElement('summary');
        box.open=true;box.className='message tool remote-output';
        summary.textContent=`${d.step}. ${d.tool} · running`;
        const description=document.createElement('pre');description.textContent=d.description;
        box.append(summary,description);
        const job={summary};
        for(const channel of ['stdout','stderr']){
          const output=document.createElement('pre');output.className=channel;box.append(output);job[channel]=output;
        }
        remoteJobs.set(d.step,job);
        updateMessages(()=>$('messages').append(box));
      }
      else if(ev.type==='remote_output'){
        const d=ev.data,output=remoteJobs.get(d.step)?.[d.stream];
        if(output)updateMessages(()=>output.append(document.createTextNode(d.text)));
      }
      else if(ev.type==='remote_result'){
        const job=remoteJobs.get(ev.data.step);
        if(job)updateMessages(()=>{job.summary.textContent=remoteResult(ev.data);});
      }
      else if(ev.type==='remote_progress'){
        const d=ev.data;
        setStreamStatus(`${d.tool} · ${d.status} · ${d.elapsed}s`,`${d.limit-d.round} steps left`,'progress-'+d.round);
      }
      else if(ev.type==='status'&&ev.data.message==='processor_queued'){
        setStreamStatus('Queued for a processor',ev.data.model+' · Stop cancels this request','queued');
      }
      else if(ev.type==='status'&&ev.data.message==='processor_loading'){
        setStreamStatus('Checking GPU placement',ev.data.model,'processor-loading');
      }
      else if(ev.type==='status'&&ev.data.message==='processor_assigned'){
        processor=ev.data;setStreamStatus('Preparing model',processor.model,'assigned');
      }
      else if(ev.type==='status'&&ev.data.message==='coding_recovery'){
        const reasons={empty_response:'The model returned no usable file action.',workspace_write_failed:'The attempted file change was rejected; current files remain safe.',workspace_write_required:'The model answered without making the requested file change.',workspace_not_used:'The model did not inspect or modify the workspace.'};
        setStreamStatus('Retrying with a stricter workspace instruction',`${reasons[ev.data.reason]||'The coding task is not yet complete.'} Next is round ${ev.data.next_round||'?'} of ${ev.data.max_rounds||'?'}.`,'coding-recovery');
      }
      else if(ev.type==='status'&&ev.data.message==='site_check_recovery'){
        setStreamStatus('Preparing fixes for browser-check findings',`${ev.data.failed_checks||'Some'} check${ev.data.failed_checks===1?'':'s'} still need attention · next is round ${ev.data.next_round||'?'} of ${ev.data.max_rounds||'?'}.`,'site-check-recovery');
      }
      else if(ev.type==='status'&&ev.data.message==='viewport_check_required'){
        const missing=Object.entries(ev.data.missing_widths||{})
          .map(([site,widths])=>`${site} · ${widths.map(width=>`${width}px`).join(', ')}`).join(' · ');
        setStreamStatus('Waiting for browser verification',missing,'viewport-check-required');
      }
      else if(ev.type==='status'&&ev.data.message==='post_write_verification'){
        setStreamStatus('Verifying the saved change',`${(ev.data.paths||[]).join(', ')||'Changed code'} · checking behavior before claiming completion · next is round ${ev.data.next_round||'?'}.`,'post-write-verification');
      }
      else if(ev.type==='status'&&ev.data.message==='model_round'){
        currentRound=ev.data.round;
        const detail=[roundLabel(ev.data),ev.data.recovery?'Corrective pass; earlier confirmed file changes are preserved.':ev.data.thinking?'Thinking is enabled for this call.':'Waiting for a direct action or answer.'].filter(Boolean).join(' · ');
        setStreamStatus(ev.data.recovery_kind==='workspace_action'?'Waiting for the model to choose a workspace action':ev.data.recovery_kind==='site_check'?'Waiting for the model to fix the checked page':'Waiting for the model',detail,`model-${ev.data.round}`);
      }
      else if(ev.type==='status'&&ev.data.message==='prompt_processing'){
        kvCacheDetail='KV cache: checking for this model call';
        const estimate=Number(ev.data.estimated_prompt_tokens);
        const detail=[currentRound?`Model call round ${currentRound}`:'',Number.isFinite(estimate)&&estimate>0?`approximately ${estimate.toLocaleString()} input tokens`:'Input size unavailable','The estimate includes safety headroom and is not a percentage.'].filter(Boolean).join(' · ');
        setStreamStatus('Ollama is processing the prompt',detail,`prompt-${currentRound||'unknown'}`,true);
      }
      else if(ev.type==='status'&&ev.data.message==='kv_cache'){
        const seconds=Number(ev.data.prompt_processing_seconds);
        if(ev.data.cache_reported){
          const cached=Number(ev.data.cached_prompt_tokens),prompt=Number(ev.data.prompt_tokens);
          const ratio=Number(ev.data.cache_hit_ratio);
          kvCacheDetail=cached>0
            ?`KV cache reused ${cached.toLocaleString()} of ${prompt.toLocaleString()} prompt tokens${Number.isFinite(ratio)?` (${Math.round(ratio*100)}%)`:''}`
            :'KV cache: Ollama reported no reused prompt tokens';
          if(Number.isFinite(seconds))kvCacheDetail+=` · prompt processed in ${seconds.toFixed(1)}s`;
        }else if(ev.data.state==='benefit_detected')kvCacheDetail=`KV cache: reuse benefit inferred from timing${Number.isFinite(seconds)?` · prompt processed in ${seconds.toFixed(1)}s`:''}`;
        else if(ev.data.state==='not_detected')kvCacheDetail='KV cache: no reuse benefit inferred from timing';
        else kvCacheDetail=`KV cache: reuse uncertain${ev.data.baseline_available?'':' · timing baseline not available yet'}`;
        renderStreamStatus();
      }
      else if(ev.type==='status'&&ev.data.message==='tool_start'){
        currentRound=ev.data.round;
        let title=`Running ${toolLabel(ev.data.tool)}`;
        if(ev.data.tool==='workspace_files')title=ev.data.operation==='read'?'Reading workspace file':ev.data.operation==='list'?'Listing workspace files':ev.data.operation==='edit'?'Applying file edit':ev.data.operation==='create'?'Creating workspace file':title;
        else if(ev.data.tool==='page_check')title='Checking the page in an isolated browser';
        const target=ev.data.path||ev.data.site||'',width=ev.data.width?`${ev.data.width}px viewport`:'';
        setStreamStatus(title,[target,width,roundLabel(ev.data)].filter(Boolean).join(' · '),`tool-${ev.data.round}-${ev.data.tool}-${ev.data.operation||''}-${target}-${width}`);
      }
      else if(ev.type==='status'&&ev.data.message==='workspace_recursive_discovery')setStreamStatus('Finding workspace files','Scanning the bounded workspace tree in one tool call instead of walking each directory.','workspace-discovery');
      else if(ev.type==='status'&&ev.data.message==='tool_loop_recovery')setStreamStatus('Recovering from repeated file reads',`${ev.data.path||'The unchanged file'} was already returned · requesting one concrete edit next.`,`tool-loop-recovery-${ev.data.round}`);
      else if(ev.type==='status'&&ev.data.message==='routing_tools')setStreamStatus('Deciding whether a tool is needed','A small routing pass is inspecting the request.','routing');
      else if(ev.type==='status'&&ev.data.message==='routed_tool')setStreamStatus(`Preparing ${toolLabel(ev.data.tool)}`,roundLabel(ev.data),'routed-tool');
      else if(ev.type==='status'&&ev.data.message==='text_tool_call_recovered')setStreamStatus('Interpreting the model’s workspace request',`The model returned a valid ${toolLabel(ev.data.tool)} call as text; it will use the normal validated tool path.`,'text-tool-recovery');
      else if(ev.type==='status'&&ev.data.message==='tool_call_parse_recovered')setStreamStatus('Recovered Ollama’s tool-call formatting error',`The raw arguments uniquely matched ${toolLabel(ev.data.tool)} and passed its schema validation.`,'tool-parse-recovery');
      else if(ev.type==='status'&&ev.data.message==='required_tool_retry')setStreamStatus('Asking the model to use the required tool',`The previous response skipped it · round ${ev.data.round}.`,'required-tool-retry');
      else if(ev.type==='status'&&ev.data.message==='selection_retry')setStreamStatus('Resolving which source result was intended',`The previous tool result was ambiguous · round ${ev.data.round}.`,'selection-retry');
      else if(ev.type==='status'&&ev.data.message==='router_enabled_for_memory')setStreamStatus('Using compact tool routing','The full tool list does not fit the current RAM-safe context. Your saved router setting is unchanged.','router-memory-fallback');
      else if(ev.type==='status'&&ev.data.message==='context_increase_unavailable')setStreamStatus('No RAM-safe context increase available',`Current context: ${Number(ev.data.context_tokens).toLocaleString()} tokens · RAM-safe limit: ${Number(ev.data.safe_context_tokens).toLocaleString()} tokens.`,'context-increase-unavailable');
      else if(ev.type==='status'&&ev.data.message==='output_budget_reduced')setStreamStatus(`Output limit reduced to ${Number(ev.data.effective_tokens).toLocaleString()} tokens`,`${ev.data.router_overridden_for_memory?'Compact tool routing was enabled for this request. ':''}Available RAM supports a smaller response than the configured maximum of ${Number(ev.data.requested_tokens).toLocaleString()} tokens. Saved settings are unchanged.`,'output-budget-reduced');
      else if(ev.type==='heartbeat'&&ev.data.active&&Number(ev.data.silent_seconds)>=30
              &&!['queued','processor-loading','stopping','tool-result'].some(prefix=>statusPhase.key.startsWith(prefix))){
        const silent=Math.round(Number(ev.data.silent_seconds));
        const runner=ev.data.runner;
        const observed=runner?.phase==='prompt_processing'&&Number.isFinite(Number(runner.prompt_percent))
          ?`Local runner log (best effort): prompt processing ${Number(runner.prompt_percent).toFixed(0)}%.`
          :runner?.phase==='buffered_generation'&&Number.isFinite(Number(runner.generated_tokens))
            ?`Local runner log (best effort): about ${Number(runner.generated_tokens).toLocaleString()} buffered tokens at ${Number(runner.tokens_per_second||0).toFixed(1)} tok/s.`:'';
        setStreamStatus('Ollama is still working',[`The request remains open, but Ollama has released no stream data for ${silent}s.`,observed||'It may be processing the prompt or buffering a structured tool call.'].join(' '),'ollama-buffered');
      }
      else if(ev.type==='context_usage')updateContext(ev.data);
      else if(ev.type==='context_required')contextDialog(ev.data);
      else if(ev.type==='context_resolved'){state.contextDecision=null;$('context-dialog').classList.add('hidden');}
      else if(ev.type==='generation_restart')updateMessages(()=>{
        if(thought)thought.content.textContent='';
        if(answer)answer.textContent='';
        if(ev.data.message)message('tool',ev.data.message,'Generation restarted');
      });
      else if(ev.type==='thinking'){setStreamStatus('Model is reasoning',currentRound?`Model call round ${currentRound}.`:'Waiting for a usable answer or tool action.','thinking');if(!thought)thought=thinkingMessage();updateMessages(()=>{thought.content.textContent+=ev.data;});}
      else if(ev.type==='content'){setStreamStatus('Receiving the answer',currentRound?`Model call round ${currentRound}.`:'The model is streaming text.','content');const content=ensureAnswer();updateMessages(()=>{content.textContent+=ev.data;});}
      else if(ev.type==='tool'){setStreamStatus(`${toolLabel(ev.data.name)} finished`,`Result received from round ${ev.data.round}; preparing the next step.`,`tool-result-${ev.data.round}-${ev.data.name}`);message('tool',ev.data.preview,'Tool');}
      else if(ev.type==='metrics')message('metrics',`${ev.data.model}${processorMetric(processor)} · ${ev.data.elapsed_seconds}s · input ${ev.data.prompt_tokens} · generated ${ev.data.generated_tokens}${workspaceMetric(ev.data)}`,'Metrics');
      else if(ev.type==='done'){
        saved=ev.data.persisted;completedSuccessfully=ev.data.success===true;
        if(saved&&Number.isInteger(ev.data.turn_index)&&ev.data.retry_key)savedReference=ev.data;
        if(typeof ev.data.answer==='string')updateMessages(()=>{ensureAnswer().textContent=ev.data.answer;});
        if(ev.data.stop_reason==='selection_required')selectionOptionsToShow=ev.data.selection_options;
        if(ev.data.success===false)message('tool',`${ev.data.message||'The attempt did not finish.'} Retry is available.${diagnosticReference(ev.data.diagnostic_id)}`,'Attempt did not finish');
        else if(completedSuccessfully&&!completionChimed){completionChimed=true;playCompletionChime();}
      }
      else if(ev.type==='cancelled')message('tool',ev.data.message,'Stopped');
      else if(ev.type==='error')throw new Error(ev.data.message+diagnosticReference(ev.data.diagnostic_id));
    }
    let reconnects=0;
    while(!terminal){
      const reader=response.body.getReader(),decoder=new TextDecoder();let buffer='';
      state.streamReader=reader;
      try{
        while(true){
          // The server sends heartbeats during image processing. A silent
          // connection can be replaced without cancelling the server worker.
          streamTimer=setTimeout(()=>reader.cancel().catch(()=>{}),45000);
          const {value,done}=await reader.read();clearTimeout(streamTimer);
          if(epoch!==state.viewEpoch)return;
          buffer+=decoder.decode(value||new Uint8Array(),{stream:!done});
          const lines=buffer.split('\n');buffer=lines.pop();for(const line of lines)if(line)handle(JSON.parse(line));
          if(done){if(buffer.trim())handle(JSON.parse(buffer));break;}
        }
        if(terminal)break;
        throw new Error('Generation connection ended before completion.');
      }catch(err){
        clearTimeout(streamTimer);await reader.cancel().catch(()=>{});
        if(epoch!==state.viewEpoch)return;
        if(terminal||!generationId||reconnects++>=3)throw err;
        setStreamStatus(stopRequested?'Stopping generation':'Reconnecting to generation',stopRequested?'The server is still finishing cancellation.':`The model keeps running on the PC; reconnect attempt ${reconnects} of 3.`,stopRequested?'stopping':`reconnect-${reconnects}`);
        response=await fetch(`/api/chats/${encodeURIComponent(chatId)}/generation/${encodeURIComponent(generationId)}?after=${lastEvent}`,{headers:authHeaders()});
        if(!response.ok)throw new Error('Could not reconnect. Reopen this chat to restore its current state.');
      }
    }
    await loadChats();
  }catch(err){if(epoch===state.viewEpoch)message('tool',err.message,'Error');}
  finally{
    clearTimeout(streamTimer);clearInterval(statusTimer);
    if(epoch!==state.viewEpoch)return;
    const follow=followsLatest();
    const viewport=follow?null:messageViewport(streamStatus.parentElement);
    streamStatus.parentElement.remove();
    state.streamReader=null;
    if(state.stopGeneration===requestStreamStop)state.stopGeneration=null;
    if(thought){thought.details.open=false;thought.details.dataset.live='false';}
    // A stopped or failed request still has a retry action, even before any answer text.
    for(const {summary} of remoteJobs.values())if(summary.textContent.endsWith('· running'))summary.textContent=summary.textContent.replace(/running$/,'outcome unconfirmed');
    ensureAnswer();actions.copy.disabled=!answer.textContent;actions.speak.disabled=!answer.textContent.trim();
    state.contextDecision=null;$('context-dialog').classList.add('hidden');state.busy=false;state.generating=false;$('model').disabled=false;
    if(selectionOptionsToShow&&savedReference){
      wikipediaSelectionActions(answer.parentElement,selectionOptionsToShow,option=>{
        generateTurn({text,previews,coding_mode:requestCodingMode,router_disabled:requestRouterDisabled,
          retry:{retry_turn:savedReference.turn_index,retry_key:savedReference.retry_key,
            wikipedia_selection:{title:option.title,lang:option.lang}},
          selectionLabel:`Selected Wikipedia article: ${option.title}`});
      });
    }
    if(saved){
      imageError('');if(completedSuccessfully&&previews.length)state.historyMedia.push(...previews.map(({mime_type})=>({mime_type})));
      if(consumeDraft)clearAttachments();
      if(options.isEdit)cancelEditing(false);
      if(savedReference&&!user.parentElement.querySelector('.user-edit')){
        const edit=document.createElement('button');edit.type='button';edit.className='user-edit';edit.textContent='Edit';
        edit.onclick=()=>beginEditing({instruction:text,remote_host:remoteHost,retry_key:savedReference.retry_key,attachments:previews},savedReference.turn_index,chatId);
        userActions.insertBefore(edit,userActions.lastChild);
      }
    }else if(consumeDraft&&!$('prompt').value)$('prompt').value=draft;
    updateComposer();$('delete-chat').disabled=!state.chat;$('stop').classList.add('hidden');$('stop').disabled=false;
    if(viewport)restoreMessageViewport(viewport);
    if(saved&&retry){
      const retryViewport=viewport&&{
        ...viewport,turnIndex:viewport.anchor===answer.parentElement?savedReference?.turn_index:null,
      };
      await openChat(chatId,false,retryViewport);return;
    }
    if(follow){
      scrollToLatest();
      $('prompt').focus({preventScroll:true});
    }
  }
}
$('prompt-form').onsubmit=e=>{
  e.preventDefault();
  const draft=$('prompt').value.trim();
  if((!draft&&!state.attachments.length)||!state.chat||state.busy||$('send').disabled)return;
  if(state.editing){
    const editing={...state.editing};
    generateTurn({text:draft,consumeDraft:true,isEdit:true,remote_host:editing.remote_host,previews:editing.attachments,
      retry:{retry_turn:editing.turnIndex,retry_key:editing.retryKey,edited_message:draft},
      imageLoader:async index=>{
        const response=await fetch(`/api/chats/${encodeURIComponent(state.chat)}/images/${editing.turnIndex}/${index}`,{headers:authHeaders()});
        if(!response.ok)throw new Error('Saved image is unavailable.');return response.blob();
      }});
    return;
  }
  const audio=state.attachments.some(item=>mediaCapability(item)==='audio');
  const visual=state.attachments.some(item=>mediaCapability(item)==='vision');
  const fallback=audio?(visual?'Describe the images and transcribe the audio.':'Transcribe the attached audio.'):state.attachments.some(item=>item.videoFrame)?'Describe what happens across these video frames in chronological order.':'Describe these images.';
  generateTurn({text:draft||(rawMode.checked?'':fallback),consumeDraft:true,
                images:state.attachments.map(({data,name,source_url})=>({data,name,source_url})),
                previews:[...state.attachments]});
};
const touchKeyboard=matchMedia('(pointer: coarse) and (hover: none)');
const promptInput=$('prompt');
function updatePromptEnterHint(){
  promptInput.enterKeyHint=touchKeyboard.matches?'enter':'send';
}
touchKeyboard.addEventListener('change',updatePromptEnterHint);
updatePromptEnterHint();
promptInput.onkeydown=e=>{
  if(!touchKeyboard.matches&&e.key==='Enter'&&!e.shiftKey&&!e.isComposing){
    e.preventDefault();
    $('prompt-form').requestSubmit();
  }
};
connect().catch(e=>{$('auth-error').textContent=e.message;});

function processorMetric(info){
  return info?.device?' · '+info.device.toUpperCase()+(info.wait_seconds>=1?' · waited '+Math.round(info.wait_seconds)+'s':''):'';
}
const processorDialog=$('processor-dialog');
function processorSummary({screen,active,waiting}){
  const running=['cpu','gpu'].map(device=>{
    const job=active[device];
    return device.toUpperCase()+' · '+(job?job.model+' ('+job.source+')':'Free');
  });
  return [...running,'Display · '+screen,'Waiting · '+waiting.length,
    ...waiting.map(job=>job.source+' · '+job.model+' · '+Math.floor(job.wait_seconds)+'s')];
}
function renderProcessors(processors){
  $('processor-live').replaceChildren(...processorSummary(processors).map(text=>{
    const line=document.createElement('div');line.textContent=text;return line;
  }));
}
let processorTimer;
async function pollProcessors(){
  if(!processorDialog.open||notificationsDialog.open||document.hidden)return;
  try{renderProcessors((await api('/api/inference/availability')).processors);}
  catch(_err){systemText('processor-live','Processor status unavailable');}
}
function parallelOutcome(test){
  if(!Number.isFinite(test.cpu_slowdown_percent))return 'No usable measurement';
  if(test.verified===false)return 'Comparable simultaneous generation was not verified';
  return 'CPU time '+(test.cpu_slowdown_percent>0?'+':'')+test.cpu_slowdown_percent.toFixed(1)+'% · '+
    Math.abs(test.total_saved_seconds).toFixed(2)+'s '+(test.total_saved_seconds>0?'faster':'slower')+' overall';
}
function renderProcessorSettings({settings,models,processors}){
  renderProcessors(processors);
  $('processor-enabled').checked=settings.enabled;
  $('processor-screen').checked=settings.allow_screen_on;
  $('processor-models').replaceChildren(...models.map(model=>{
    const row=document.createElement('div'),label=document.createElement('label'),box=document.createElement('input');
    box.type='checkbox';box.value=model.name;box.disabled=!model.compatible;
    box.checked=model.compatible&&settings.models.includes(model.name);
    const name=document.createElement('span');name.textContent=model.name;
    const size=document.createElement('small');size.textContent=systemBytes(model.size);
    const speed=document.createElement('strong');
    speed.textContent=Number.isFinite(model.gpu_tps)?model.gpu_tps.toFixed(2)+' tok/s':'Untested';
    label.append(box,name,size,speed);row.append(label);
    const descriptions=model.tests.map(test=>{
      const pass=test.current&&test.passed;
      const note=document.createElement('small');
      if(pass)note.className='processor-pass';
      note.textContent=(pass?'Passed':test.current?'Queued':'Retest needed')+' · '+test.cpu_model+' ('+
        test.cpu_workload+') + '+test.gpu_workload+' · '+parallelOutcome(test);
      return note;
    });
    if(!descriptions.length){
      const note=document.createElement('small');
      note.textContent=model.compatible?'No parallel test yet':'Generation unavailable';
      descriptions.push(note);
    }
    row.append(...descriptions);return row;
  }));
  $('processor-controls').disabled=false;
}
$('settings-button').onclick=async()=>{
  setHistoryMenu(false);processorDialog.showModal();
  if($('processor-form').hidden)return;
  $('processor-controls').disabled=true;
  systemText('processor-status','Loading settings…');
  try{
    renderProcessorSettings(await api('/api/settings/processor'));
    systemText('processor-status','');
    if(processorDialog.open)processorTimer=setInterval(pollProcessors,2500);
  }catch(err){systemText('processor-status',err.message);}
};
$('processor-close').onclick=()=>processorDialog.close();
processorDialog.onclose=()=>clearInterval(processorTimer);
$('processor-form').onsubmit=async event=>{
  event.preventDefault();
  const settings={enabled:$('processor-enabled').checked,allow_screen_on:$('processor-screen').checked,
    models:[...$('processor-models').querySelectorAll('input:checked')].map(box=>box.value)};
  $('processor-controls').disabled=true;
  try{
    renderProcessorSettings(await api('/api/settings/processor',{method:'PUT',body:JSON.stringify(settings)}));
    systemText('processor-status','Saved. Running tasks will finish on their current processor.');
  }catch(err){systemText('processor-status',err.message);}
  finally{$('processor-controls').disabled=false;}
};
$('processor-test').onclick=()=>{
  processorDialog.close();openSystemDashboard(true);
  $('parallel-panel').open=true;$('parallel-panel').scrollIntoView({block:'nearest'});
};

const moreMenu=$('more-menu');
const sitesButton=$('sites-button');
$('more-menu-items').addEventListener('click',event=>{
  if(event.target.closest('button'))moreMenu.open=false;
});
document.addEventListener('click',event=>{
  if(moreMenu.open&&!moreMenu.contains(event.target))moreMenu.open=false;
});

sitesButton.onclick=async()=>{
  setHistoryMenu(false);
  try {
    const response=await fetch('/api/sites',{headers:authHeaders()});
    if(!response.ok)throw new Error('Could not load sites.');
    const data=await response.json();
    const dialog=document.createElement('dialog');
    const title=document.createElement('h3');title.textContent='Site previews';dialog.append(title);
    const note=document.createElement('p');note.textContent='Generated pages run on a separate preview port. Create sites/<name>/index.html in Coding workspace.';dialog.append(note);
    for(const site of data.sites){
      const row=document.createElement('p'),link=document.createElement('a');
      const url=new URL(location.origin);url.port=String(data.preview_port);url.pathname=site.path;
      link.href=url.href;link.target='_blank';link.rel='noopener noreferrer';link.textContent=site.name;
      row.append(link);dialog.append(row);
    }
    if(!data.sites.length){const empty=document.createElement('p');empty.textContent='No sites yet.';dialog.append(empty);}
    const close=document.createElement('button');close.textContent='Close';close.onclick=()=>dialog.close();dialog.append(close);
    dialog.addEventListener('close',()=>dialog.remove());
    document.body.append(dialog);dialog.showModal();
  } catch(error){alert(error.message);}
};

const telegramDialog=$('telegram-dialog');
const telegramStatus=$('telegram-status');
const telegramFields=$('telegram-fields');
const telegramSave=$('telegram-save');
const telegramRoutes=['text','vision','audio','video','task'];
let telegramSubmitting=false;
let telegramThinkingRequest=0;
let telegramStaticThinking='auto';
let telegramModelOptions=[];
let telegramContacts=[];
let telegramAllowedUsers=[];
let telegramBlockedUsers=[];

function telegramRouteModels(route){
  const capability=({vision:'vision',audio:'audio',video:'vision',text:'completion',task:'completion'})[route];
  return telegramModelOptions.filter(item=>item.capabilities?.includes(capability)).map(item=>item.name);
}
function fillTelegramModel(select,names,selected,placeholder='Choose a model'){
  const options=[new Option(placeholder,'')];
  options.push(...names.map(name=>new Option(name,name)));
  if(selected&&!names.includes(selected)){
    const stale=new Option(`Currently selected but unsupported: ${selected}`,selected);stale.disabled=true;options.push(stale);
  }
  select.replaceChildren(...options);
  select.value=selected||'';
}
function renderTelegramUserList(){
  const allow=$('telegram-access').value==='restricted';
  const selected=allow?telegramAllowedUsers:telegramBlockedUsers;
  $('telegram-user-list-title').textContent=allow?'Allowed users':'Blocked users';
  const options=$('telegram-user-options');
  options.replaceChildren(...telegramContacts.map(contact=>{
    const option=new Option(`${contact.name||contact.username||'Telegram user'}${contact.username?` (@${contact.username})`:''} · ID ${contact.id}`,
      contact.username?`@${contact.username}`:String(contact.id));return option;
  }));
  $('telegram-user-list').replaceChildren(...selected.map(id=>{
    const contact=telegramContacts.find(item=>item.id===id);
    const label=contact?`${contact.name||contact.username||id}${contact.username?` (@${contact.username})`:''} · ${id}`:`Telegram user ${id}`;
    const row=document.createElement('div');row.className='telegram-user-chip';
    const name=document.createElement('span');name.textContent=label;row.append(name);
    const remove=document.createElement('button');remove.type='button';remove.textContent='Remove';
    remove.onclick=()=>{if(allow)telegramAllowedUsers=telegramAllowedUsers.filter(value=>value!==id);
      else telegramBlockedUsers=telegramBlockedUsers.filter(value=>value!==id);renderTelegramUserList();};
    row.append(remove);return row;
  }));
}
function addTelegramUser(){
  const raw=$('telegram-user-input').value.trim();if(!raw)return;
  const normalized=raw.replace(/^@/,'').toLowerCase();
  const contact=telegramContacts.find(item=>String(item.id)===raw||
    (item.username||'').toLowerCase()===normalized||(item.name||'').toLowerCase()===normalized);
  const id=contact?.id||( /^\d+$/.test(raw)&&Number.isSafeInteger(Number(raw))?Number(raw):null);
  if(!id){telegramStatus.textContent='Choose a known username from the list, or enter the Telegram user ID. A user must message the bot before their username can be resolved.';return;}
  const list=$('telegram-access').value==='restricted'?telegramAllowedUsers:telegramBlockedUsers;
  if(!list.includes(id))list.push(id);
  $('telegram-user-input').value='';renderTelegramUserList();
}
$('telegram-user-add').onclick=addTelegramUser;
$('telegram-user-input').onkeydown=event=>{if(event.key==='Enter'){event.preventDefault();addTelegramUser();}};

async function refreshTelegramThinking(preferred='auto'){
  const request=++telegramThinkingRequest;
  const model=$('telegram-model').value,select=$('telegram-thinking');
  showThinkingOptions(select,{values:preferred==='auto'?[]:[preferred]},preferred);
  select.disabled=true;
  if(!model)return;
  try{
    const result=await api(`/api/models/capabilities?model=${encodeURIComponent(model)}`);
    if(request!==telegramThinkingRequest)return;
    showThinkingOptions(select,result.thinking||{},preferred);
    select.disabled=select.options.length<=1;
    select.title=select.disabled?'This model has no thinking control.':'Options reported for this model.';
  }catch{
    if(request===telegramThinkingRequest)select.title='Could not load thinking options for this model.';
  }
}
$('telegram-model').onchange=()=>{
  telegramStaticThinking='auto';
  refreshTelegramThinking();
};
$('telegram-thinking').onchange=()=>{telegramStaticThinking=$('telegram-thinking').value;};
$('telegram-model-mode').onchange=()=>{
  const dynamic=$('telegram-model-mode').value==='dynamic';
  $('telegram-static-model').hidden=dynamic;
  $('telegram-thinking-field').hidden=dynamic;
  document.querySelectorAll('.telegram-dynamic-model').forEach(label=>{label.hidden=!dynamic;});
  if(dynamic)telegramThinkingRequest++;
  else refreshTelegramThinking(telegramStaticThinking);
};

function syncTelegramTemperature(){
  const slider=$('telegram-temperature');
  const useDefault=$('telegram-default-temperature').checked;
  slider.disabled=useDefault;
  $('telegram-temperature-value').value=useDefault?'Model default':slider.value;
}
$('telegram-temperature')?.addEventListener('input',syncTelegramTemperature);
$('telegram-default-temperature')?.addEventListener('change',syncTelegramTemperature);

function showTelegramSettings(settings){
  telegramFields.disabled=!settings.configurable;
  telegramSave.disabled=!settings.configurable;
  telegramStatus.textContent=settings.configurable?settings.status:
    'Open http://localhost on the server PC to configure this bot, or enable web app token authentication for setup from your phone.';
  if(!settings.configurable)return;
  $('telegram-token').value='';
  $('telegram-token').placeholder=settings.token_saved?'Saved token · leave blank to keep it':'Paste the BotFather token';
  $('telegram-remove').disabled=!settings.token_saved;
  telegramModelOptions=settings.model_options||Array.from($('model').options,option=>({name:option.value,capabilities:['completion']})).filter(item=>item.name);
  const textNames=telegramRouteModels('text');
  fillTelegramModel($('telegram-model'),textNames,settings.model,'Choose a text model');
  for(const route of telegramRoutes){
    const selected=settings.models?.[route]||'';
    fillTelegramModel($(`telegram-model-${route}`),telegramRouteModels(route),selected);
    fillTelegramModel($(`telegram-fallback-${route}`),telegramRouteModels(route),settings.fallback_models?.[route]||'','No fallback');
  }
  telegramContacts=settings.contacts||[];
  telegramAllowedUsers=[...(settings.allowed_users||[])];
  telegramBlockedUsers=[...(settings.blocked_users||[])];
  telegramStaticThinking=settings.thinking;
  $('telegram-model-mode').value=settings.model_mode||'static';
  $('telegram-model-mode').onchange();
  $('telegram-device').value=settings.device||'auto';
  $('telegram-instructions').value=settings.instructions;
  $('telegram-access').value=settings.allow_all?'anyone':'restricted';
  $('telegram-idle').value=settings.idle_minutes;
  $('telegram-output').value=settings.max_output_tokens;
  syncTokenLimit('telegram-output');
  if($('telegram-temperature')){
    $('telegram-default-temperature').checked=settings.temperature==null;
    restoreTemperature('telegram-temperature',settings.temperature??0.8);
    syncTelegramTemperature();
  }
  $('telegram-enabled').checked=settings.enabled;
  $('telegram-access').onchange();
}

$('telegram-access').onchange=()=>{
  renderTelegramUserList();
};
$('telegram-button').onclick=async()=>{
  setHistoryMenu(false);
  telegramFields.disabled=true;
  telegramSave.disabled=true;
  telegramStatus.textContent='Loading settings…';
  telegramDialog.showModal();
  try{showTelegramSettings(await api('/api/telegram'));}
  catch(error){telegramStatus.textContent=error.message;}
};
$('telegram-close').onclick=()=>telegramDialog.close();
telegramDialog.addEventListener('close',()=>{$('telegram-token').value='';});

async function telegramAction(action){
  if(telegramSubmitting)return;
  telegramSubmitting=true;
  telegramFields.disabled=true;
  telegramSave.disabled=true;
  try{await action();}
  catch(error){telegramStatus.textContent=error.message;}
  finally{
    telegramSubmitting=false;
    telegramFields.disabled=false;
    telegramSave.disabled=false;
  }
}

$('telegram-test').onclick=()=>telegramAction(async()=>{
  telegramStatus.textContent='Checking Telegram…';
  const token=$('telegram-token').value.trim();
  const identity=await api('/api/telegram/test',{method:'POST',body:JSON.stringify(token?{token}:{})});
  telegramStatus.textContent=identity.webhook_configured
    ?`Connected as @${identity.username}. Remove its existing webhook before enabling polling.`
    :`Connected as @${identity.username}.`;
});
$('telegram-form').onsubmit=event=>{
  event.preventDefault();
  telegramAction(async()=>{
    const token=$('telegram-token').value.trim();
    const modelMode=$('telegram-model-mode').value;
    const modelSettings=modelMode==='dynamic'
      ?{models:Object.fromEntries(telegramRoutes.map(route=>[route,$(`telegram-model-${route}`).value]))}
      :{model:$('telegram-model').value,thinking:$('telegram-thinking').value};
    const fallback_models=Object.fromEntries(telegramRoutes.map(route=>[route,$(`telegram-fallback-${route}`).value]));
    const body={enabled:$('telegram-enabled').checked,model_mode:modelMode,...modelSettings,
      fallback_models,
      device:$('telegram-device').value,
      instructions:$('telegram-instructions').value,allow_all:$('telegram-access').value==='anyone',
      allowed_users:telegramAllowedUsers,blocked_users:telegramBlockedUsers,idle_minutes:Number($('telegram-idle').value),
      max_output_tokens:Number($('telegram-output').value),...(token?{token}:{})};
    if($('telegram-temperature')){
      body.temperature=$('telegram-default-temperature').checked?null:Number($('telegram-temperature').value);
    }
    showTelegramSettings(await api('/api/telegram',{method:'PUT',body:JSON.stringify(body)}));
    telegramStatus.textContent='Settings saved.';
  });
};
$('telegram-remove').onclick=()=>{
  if(!confirm('Disable the bot and clear its saved token and conversations?'))return;
  telegramAction(async()=>{
    showTelegramSettings(await api('/api/telegram',{method:'PUT',body:JSON.stringify({token:'',enabled:false})}));
    telegramStatus.textContent='Bot token and local conversations removed.';
  });
};

// Camera and watch management. All credentials stay write-only in the browser.
const cameraDialog = $('cameras-dialog');
const watchDialog = $('watches-dialog');
let cameraRecords = [], watchRecords = [], editingCamera = '', editingWatch = '', inspectedCamera = '';
let cameraHistoryTimer = null, cameraHistoryRequest=0;
let cameraEvents=[], selectingCameraEvents=false, selectedCameraEvents=new Set(), deletingCameraEvents=false;
const cameraThumbnailCache=new Map();
let cameraRuleDrafts=[], editingRuleIndex=0, newRuleCounter=0;
const deviceRequest = (path, method, body={}) => api(path, {method, headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
function deviceButton(label, action, className='') {
  const button = document.createElement('button');
  button.type = 'button'; button.textContent = label; button.className = className;
  button.onclick = async () => { button.disabled = true; try { await action(); } finally { button.disabled = false; } };
  return button;
}
function deviceRow(name, detail, buttons) {
  const row=document.createElement('div'); row.className='device-row';
  const title=document.createElement('strong'); title.textContent=name;
  const status=document.createElement('small'); status.textContent=detail;
  row.append(title,status);
  if(buttons.length){
    const actions=document.createElement('div'); actions.className='device-actions'; actions.append(...buttons);row.append(actions);
  }
  return row;
}
async function cameraAction(action) {
  try { await action(); } catch (error) { $('cameras-status').textContent=error.message; }
}
async function watchAction(action) {
  try { await action(); } catch (error) { $('watches-status').textContent=error.message; }
}
const cameraPromptsDialog=$('camera-prompts-dialog');
let cameraPrompts=[], editingPrompt='', promptSaveFromCamera=false;
function refreshPromptSelector(){
  const select=$('camera-prompt-template'),text=$('camera-prompt').value.trim();
  const selected=cameraPrompts.find(item=>item.id===select.value && item.prompt===text) || cameraPrompts.find(item=>item.prompt===text);
  select.replaceChildren(new Option('Custom prompt',''),...cameraPrompts.map(item=>new Option(item.name,item.id)));
  select.value=selected?.id||'';
  $('camera-prompt-save-as').disabled=!text;
}
async function loadCameraPrompts(){
  const data=await api('/api/camera-prompts');cameraPrompts=data.prompts;
  refreshPromptSelector();
}
function useCameraPrompt(prompt){
  $('camera-prompt').value=prompt.prompt;refreshPromptSelector();$('camera-prompt-template').value=prompt.id;
}
$('camera-prompt-template').onchange=()=>{
  const prompt=cameraPrompts.find(item=>item.id===$('camera-prompt-template').value);
  if(prompt)useCameraPrompt(prompt);
};
$('camera-prompt').addEventListener('input',refreshPromptSelector);
async function promptAction(action){
  try{await action();}catch(error){$('camera-prompts-status').textContent=error.message;}
}
function editSavedPrompt(prompt={},fromCamera=false){
  pushDialogBack(cameraPromptsDialog,()=>{
    $('camera-prompt-form').hidden=true;editingPrompt='';promptSaveFromCamera=false;
  },true);
  editingPrompt=prompt.id||'';promptSaveFromCamera=fromCamera;
  $('camera-prompt-form-title').textContent=editingPrompt?'Edit prompt':'Add prompt';
  $('camera-prompt-name').value=prompt.name||'';$('camera-prompt-text').value=prompt.prompt||'';
  $('camera-prompt-form').hidden=false;$('camera-prompt-name').focus();
}
async function refreshSavedPrompts(){
  await loadCameraPrompts();
  $('camera-prompts-status').textContent=cameraPrompts.length?`${cameraPrompts.length} saved prompt${cameraPrompts.length===1?'':'s'}`:'No saved prompts yet.';
  $('camera-prompts-list').replaceChildren(...cameraPrompts.map(prompt=>{
    const buttons=[];
    if(!$('camera-form').hidden||rulesDialog.open)buttons.push(deviceButton('Use prompt',()=>{useCameraPrompt(prompt);cameraPromptsDialog.close();}));
    buttons.push(deviceButton('Edit / rename',()=>editSavedPrompt(prompt)),deviceButton('Delete',()=>promptAction(async()=>{
      if(!confirm(`Delete saved prompt ${prompt.name}?`))return;
      await deviceRequest(`/api/camera-prompts/${prompt.id}`,'DELETE');
      if(editingPrompt===prompt.id){leaveDialogView(cameraPromptsDialog);$('camera-prompt-form').hidden=true;editingPrompt='';}
      await refreshSavedPrompts();
    }),'danger'));
    return deviceRow(prompt.name,prompt.prompt,buttons);
  }));
}
async function openSavedPrompts(fromCamera=false){
  $('camera-prompt-form').hidden=true;editingPrompt='';promptSaveFromCamera=false;
  $('camera-prompts-status').textContent='Loading…';cameraPromptsDialog.showModal();
  await refreshSavedPrompts();
  if(fromCamera)editSavedPrompt({prompt:$('camera-prompt').value},true);
}
$('camera-prompts-open').onclick=()=>promptAction(openSavedPrompts);
$('camera-prompt-manage').onclick=()=>promptAction(openSavedPrompts);
$('camera-prompt-save-as').onclick=()=>promptAction(()=>openSavedPrompts(true));
$('camera-prompt-add').onclick=()=>editSavedPrompt();
$('camera-prompt-cancel').onclick=()=>{leaveDialogView(cameraPromptsDialog);$('camera-prompt-form').hidden=true;editingPrompt='';promptSaveFromCamera=false;};
$('camera-prompts-close').onclick=()=>cameraPromptsDialog.close();
cameraPromptsDialog.addEventListener('close',()=>{$('camera-prompt-form').hidden=true;editingPrompt='';promptSaveFromCamera=false;});
$('camera-prompt-form').onsubmit=event=>{
  event.preventDefault();promptAction(async()=>{
    const saved=await deviceRequest(editingPrompt?`/api/camera-prompts/${editingPrompt}`:'/api/camera-prompts',editingPrompt?'PUT':'POST',{
      name:$('camera-prompt-name').value,prompt:$('camera-prompt-text').value});
    const apply=promptSaveFromCamera;leaveDialogView(cameraPromptsDialog);$('camera-prompt-form').hidden=true;editingPrompt='';promptSaveFromCamera=false;
    await refreshSavedPrompts();
    if(apply){useCameraPrompt(saved);cameraPromptsDialog.close();}
  });
};
async function refreshCameras() {
  const data=await api('/api/cameras'); cameraRecords=data.cameras;
  $('cameras-status').textContent=data.generating?'Camera analysis is running.':`${cameraRecords.length} camera${cameraRecords.length===1?'':'s'}`;
  $('camera-list').replaceChildren(...cameraRecords.map(camera=>{
    const row=deviceRow(camera.name,
      `${camera.host}:${camera.port} · ${camera.type.toUpperCase()} · ${camera.rules?.length||1} analysis rule(s) · ${camera.status}${camera.queued?` · ${camera.queued} queued`:''}`,[
        deviceButton('Open',()=>cameraAction(()=>inspectCamera(camera.id))),
        deviceButton('Edit / rename',()=>cameraAction(()=>editCamera(camera))),
        deviceButton('Delete',()=>cameraAction(async()=>{
          if(!confirm(`Delete ${camera.name} and its camera event history?`))return;
          await deviceRequest(`/api/cameras/${camera.id}`,'DELETE');
          if(inspectedCamera===camera.id){leaveDialogView(cameraDialog);inspectedCamera='';resetCameraEvents();$('camera-inspect').hidden=true;}
          if(editingCamera===camera.id){leaveDialogView(cameraDialog);$('camera-form').hidden=true;editingCamera='';}
          await refreshCameras();
        }),'danger')]);
    const heading=document.createElement('div');heading.className='camera-card-heading';
    const toggle=deviceButton(`Monitoring ${camera.enabled?'on':'off'}`,()=>cameraAction(async()=>{
      try{await deviceRequest(`/api/cameras/${camera.id}`,'PUT',{enabled:!camera.enabled});}
      catch(error){await refreshCameras();throw error;}
      await refreshCameras();
      if(inspectedCamera===camera.id)await refreshCameraEvents();
    }),'camera-monitor-toggle');
    toggle.setAttribute('role','switch');
    toggle.setAttribute('aria-label',`Monitoring for ${camera.name}`);
    toggle.setAttribute('aria-checked',String(camera.enabled));
    const track=document.createElement('span');track.className='camera-switch-track';track.setAttribute('aria-hidden','true');
    toggle.append(track);
    heading.append(row.firstChild,toggle);row.prepend(heading);
    return row;
  }));
}
function addCameraZone(zone={name:'',rect:[0,0,100,100]}) {
  const row=document.createElement('div'); row.className='camera-zone';
  const fields=[['Name',zone.name],...['Left','Top','Right','Bottom'].map((name,i)=>[name,zone.rect[i]])];
  fields.forEach(([name,value],i)=>{
    const label=document.createElement('label'); label.textContent=name;
    const input=document.createElement('input'); input.value=value; input.required=true;
    if(i){input.type='number';input.min=0;input.max=100;input.step='any';}else input.maxLength=80;
    label.append(input);row.append(label);
  });
  row.append(deviceButton('Remove',()=>row.remove()));$('camera-zones').append(row);
}
function updateCameraMotionSensitivity(){
  const value=Number($('camera-motion-sensitivity').value);
  $('camera-motion-sensitivity-value').textContent=`${value} / 10 · ${value<5?'Lower':value<8?'Moderate':'High'}`;
}
$('camera-motion-sensitivity').oninput=updateCameraMotionSensitivity;
function cameraRules(camera={}){
  return camera.rules?.length?camera.rules:[{id:'default',name:'Analysis',prompt:camera.prompt||'',trigger:camera.trigger||'motion',interval:camera.interval??15,cooldown:camera.cooldown??120,enabled:true,output_tokens:256,notification_mode:camera.id?'prompt':'conditions',condition_join:'all',conditions:[]}];
}
function updateConditionControls(){
  const conditional=$('camera-notification-mode').value==='conditions';
  const rows=$('camera-conditions').children;
  $('camera-condition-builder').hidden=!conditional;
  $('camera-condition-add').disabled=rows.length>=8;
  for(const row of rows){
    row.querySelector('input').required=conditional;
    row.querySelector('button').disabled=rows.length<=1;
  }
}
function addCameraCondition(condition={operator:'present',prompt:''}){
  const row=document.createElement('div');row.className='camera-condition-row';
  const operatorLabel=document.createElement('label');operatorLabel.textContent='Operator';
  const operator=document.createElement('select');
  operator.append(new Option('Is present','present'),new Option('Is absent','absent'),new Option('Has changed','changed'));
  operator.value=condition.operator;operatorLabel.append(operator);
  const targetLabel=document.createElement('label');targetLabel.textContent='Condition';
  const target=document.createElement('input');target.type='text';target.maxLength=500;
  target.placeholder='e.g. a person or the position of a door';target.value=condition.prompt;targetLabel.append(target);
  const remove=deviceButton('Remove',()=>{row.remove();updateConditionControls();});
  row.append(operatorLabel,targetLabel,remove);$('camera-conditions').append(row);
  updateConditionControls();
}
function showCameraConditions(rule){
  $('camera-notification-mode').value=rule.notification_mode||'prompt';
  $('camera-condition-join').value=rule.condition_join||'all';
  $('camera-conditions').replaceChildren();
  for(const condition of rule.conditions||[])addCameraCondition(condition);
  if($('camera-notification-mode').value==='conditions'&&!$('camera-conditions').children.length)addCameraCondition();
  updateConditionControls();
}
$('camera-condition-add').onclick=()=>{if($('camera-conditions').children.length<8)addCameraCondition();};
$('camera-notification-mode').onchange=()=>{
  if($('camera-notification-mode').value==='conditions'&&!$('camera-conditions').children.length)addCameraCondition();
  updateConditionControls();
};
function saveRuleDraft(){
  const rule=cameraRuleDrafts[editingRuleIndex];if(!rule)return;
  Object.assign(rule,{name:$('camera-rule-name').value,prompt:$('camera-prompt').value,trigger:$('camera-trigger').value,
    notification_mode:$('camera-notification-mode').value,condition_join:$('camera-condition-join').value,
    conditions:Array.from($('camera-conditions').children,row=>({operator:row.querySelector('select').value,prompt:row.querySelector('input').value})),
    record_video:$('camera-trigger').value==='motion'&&$('camera-record-video').checked,video_duration:Number($('camera-video-duration').value),
    record_audio:$('camera-trigger').value==='motion'&&$('camera-record-video').checked&&$('camera-record-audio').checked,
    output_tokens:Number($('camera-output-tokens').value),interval:Number($('camera-interval').value),cooldown:Number($('camera-cooldown').value),enabled:$('camera-rule-enabled').checked});
}
function refreshRuleSelector(){
  const select=$('camera-rule-select');select.replaceChildren(...cameraRuleDrafts.map((rule,index)=>new Option(`${rule.name||`Rule ${index+1}`} · ${rule.trigger}`,String(index))));
  select.value=String(editingRuleIndex);$('camera-rule-remove').disabled=cameraRuleDrafts.length<=1;$('camera-rule-add').disabled=cameraRuleDrafts.length>=16;
}
function syncCameraVideoOption(){
  const motion=$('camera-trigger').value==='motion';
  $('camera-record-video-field').hidden=!motion;
  $('camera-record-video').disabled=!motion;
  if(!motion)$('camera-record-video').checked=false;
  const recording=motion&&$('camera-record-video').checked;
  $('camera-video-duration-field').hidden=!recording;
  $('camera-video-duration').disabled=!recording;
  $('camera-record-audio-field').hidden=!recording;
  $('camera-record-audio').disabled=!recording;
  if(!recording)$('camera-record-audio').checked=false;
}
$('camera-record-video').onchange=syncCameraVideoOption;
function showRuleDraft(index){
  editingRuleIndex=index;const rule=cameraRuleDrafts[index];
  $('camera-rule-name').value=rule.name;$('camera-rule-enabled').checked=rule.enabled;
  for(const key of ['prompt','trigger','interval','cooldown'])$('camera-'+key).value=rule[key];
  $('camera-record-video').checked=!!rule.record_video;
  $('camera-record-audio').checked=!!rule.record_audio;
  $('camera-video-duration').value=String(rule.video_duration??15);syncCameraVideoOption();
  $('camera-output-tokens').value=rule.output_tokens??256;
  $('camera-output-tokens-value').value=$('camera-output-tokens').value;
  showCameraConditions(rule);refreshRuleSelector();refreshPromptSelector();
}
$('camera-output-tokens').oninput=()=>{$('camera-output-tokens-value').value=$('camera-output-tokens').value;};
$('camera-rule-select').onchange=()=>{const next=Number($('camera-rule-select').value);saveRuleDraft();showRuleDraft(next);};
$('camera-rule-name').oninput=()=>{saveRuleDraft();refreshRuleSelector();};
$('camera-trigger').onchange=()=>{syncCameraVideoOption();saveRuleDraft();refreshRuleSelector();};
$('camera-rule-add').onclick=()=>{
  if(cameraRuleDrafts.length>=16)return;saveRuleDraft();
  cameraRuleDrafts.push({id:`rule-${Date.now()}-${++newRuleCounter}`,name:`Analysis ${cameraRuleDrafts.length+1}`,prompt:'',trigger:'periodic',interval:60,cooldown:120,enabled:true,output_tokens:256,notification_mode:'conditions',condition_join:'all',conditions:[]});showRuleDraft(cameraRuleDrafts.length-1);
};
$('camera-rule-remove').onclick=()=>{
  if(cameraRuleDrafts.length<=1)return;cameraRuleDrafts.splice(editingRuleIndex,1);showRuleDraft(Math.min(editingRuleIndex,cameraRuleDrafts.length-1));
};
// Keep drafts scoped to this visit. Opening a device dialog or editing a rule
// must not commit or discard a different camera's recipient choices.
const notificationsDialog=$('notifications-dialog'), rulesDialog=$('notification-rules');
const recipientDrafts=new Map(), ruleDrafts=new Map();
let notificationRequest=0;
const countLabel=(n,label,plural=label+'s')=>n+' '+(n===1?label:plural);
function cameraRecipientSummary(camera){
  const counts={telegram:0,watch:0,pager:0};
  for(const item of camera.destinations||[])counts[item.channel]++;
  const summary=[
    counts.telegram&&counts.telegram+' Telegram',
    counts.watch&&countLabel(counts.watch,'watch','watches'),
    counts.pager&&countLabel(counts.pager,'pager')
  ].filter(Boolean).join(' · ');
  $('camera-recipient-summary').textContent=camera.id?(summary||'No recipients selected.'):'Save the camera first to choose recipients.';
  $('camera-notifications').disabled=!camera.id;
}
function recipientGroups(targets,watches,pagers){
  const contacts=new Map(targets.telegram_contacts?.map(contact=>[contact.id,contact]));
  const telegram=targets.telegram.map(id=>{
    const contact=contacts.get(id);
    const name=[contact?.name,contact?.username?'@'+contact.username:'',id].filter(Boolean).join(' · ');
    return {id,label:name+(contact?.known===false?' · No private chat yet':'')};
  });
  return [
    {channel:'telegram',title:'Telegram',choices:telegram,
      note:!targets.telegram_enabled?'Bot disabled. Enable it to deliver alerts.':
        telegram.length?'':'Ask a contact to message the bot privately, then refresh.'},
    {channel:'watch',title:'Smart watches',choices:targets.watches.map(watch=>({
      id:watch.id,label:watch.name+(watches?.find(item=>item.id===watch.id)?.connected===false?' · Disconnected':'')
    })),note:targets.watches.length?'':'Add a smart watch to receive alerts.'},
    {channel:'pager',title:'Pagers',locked:!pagers,choices:targets.pagers.map(pager=>({
      id:pager.id,label:pager.name+(pager.enabled?'':' · Disabled')
    })),note:'Public radio broadcasts the camera name. '+(!pagers?'Manage pagers on localhost.':
      !pagers.transmitter?.enabled?'Transmitter disabled.':!targets.pagers.length?'Add a pager to receive alerts.':'')}
  ];
}
function cameraAlertRow(camera,groups,open){
  const row=document.createElement('details'),summary=document.createElement('summary'),detail=document.createElement('small');
  row.className='device-row';row.dataset.camera=camera.id;row.open=open;
  summary.append(camera.name,detail);
  const fields=document.createElement('fieldset'),status=document.createElement('small');
  fields.className='device-recipients';status.setAttribute('role','status');
  const selected=[...(recipientDrafts.get(camera.id)||camera.destinations||[])];
  function updateSummary(){
    const active=cameraRules(camera).filter(rule=>rule.enabled).length;
    detail.textContent=[countLabel(active,'enabled rule'),countLabel(selected.length,'recipient'),
      camera.enabled?'':'Monitoring off',recipientDrafts.has(camera.id)?'Unsaved recipients':'',
      ruleDrafts.has(camera.id)?'Unsaved rules':''].filter(Boolean).join(' · ');
  }
  updateSummary();
  for(const {channel,title,choices,note,locked} of groups){
    const group=document.createElement('div'),heading=document.createElement('strong');
    group.className='camera-recipient-group';heading.textContent=title;group.append(heading);
    if(note){
      const hint=document.createElement('small');hint.textContent=note;group.append(hint);
    }
    const missing=selected.filter(item=>item.channel===channel&&!choices.some(choice=>choice.id===item.recipient));
    if(missing.length){
      const hint=document.createElement('small');
      hint.textContent='Deselect unavailable recipients before saving.';group.append(hint);
    }
    const unavailable=missing.map(({recipient})=>({id:recipient,label:recipient+' · Unavailable',unavailable:true}));
    for(const choice of [...choices,...unavailable]){
      const label=document.createElement('label'),input=document.createElement('input'),text=document.createElement('span');
      const matches=item=>item.channel===channel&&item.recipient===choice.id;
      input.type='checkbox';input.checked=selected.some(matches);input.disabled=!!locked;
      text.textContent=choice.label;
      input.onchange=()=>{
        if(input.checked)selected.push({channel,recipient:choice.id});
        else selected.splice(selected.findIndex(matches),1);
        if(choice.unavailable)input.disabled=true;
        const changed=selected.length!==camera.destinations.length||selected.some(item=>
          !camera.destinations.some(saved=>saved.channel===item.channel&&saved.recipient===item.recipient));
        if(changed)recipientDrafts.set(camera.id,selected);
        else recipientDrafts.delete(camera.id);
        status.textContent='';updateSummary();
      };
      label.append(input,text);group.append(label);
    }
    fields.append(group);
  }
  const actions=document.createElement('div');actions.className='device-actions';
  const edit=deviceButton('Edit notification rules',()=>{
    if(cameraDialog.open){
      notificationsDialog.close();
      $('camera-rule-select').focus();
    }else openNotificationRules(camera,updateSummary);
  });
  const save=deviceButton('Save recipients',async()=>{
    fields.disabled=edit.disabled=true;status.textContent='Saving…';
    try{
      const saved=await deviceRequest('/api/cameras/'+camera.id,'PUT',{destinations:selected});
      Object.assign(camera,saved);recipientDrafts.delete(camera.id);updateSummary();
      if(editingCamera===camera.id)cameraRecipientSummary(saved);
      status.textContent='Recipients saved.';
    }catch(error){status.textContent=error.message;}
    finally{fields.disabled=edit.disabled=false;}
  },'primary');
  actions.append(edit,save);row.append(summary,fields,actions,status);
  return row;
}
async function refreshNotifications(focusCamera=''){
  const request=++notificationRequest;
  const list=$('notification-cameras');
  const expanded=new Set(Array.from(list.querySelectorAll('details[open]'),row=>row.dataset.camera));
  list.textContent='Loading cameras…';
  $('notification-telegram').textContent=$('notification-watches').textContent=$('notification-pagers').textContent='Loading…';
  const [data,watches,pagers]=await Promise.all([
    api('/api/cameras').catch(error=>({error:error.message})),
    api('/api/watches').then(data=>data.watches).catch(()=>null),
    api('/api/pagers').catch(()=>null)
  ]);
  if(request!==notificationRequest||!notificationsDialog.open)return;
  $('notification-watches').textContent=watches?
    watches.length+' saved · '+watches.filter(w=>w.completion_alerts).length+' with completion alerts':'Status unavailable';
  $('notification-pagers').textContent=pagers?
    pagers.pagers.filter(p=>p.enabled).length+' enabled · '+pagers.pagers.filter(p=>p.enabled&&p.completion_alerts).length+' with completion alerts'+
      (pagers.transmitter?.enabled?'':' · Transmitter off'):'Manage on localhost';
  if(data.error){list.textContent=data.error;$('notification-telegram').textContent='Status unavailable';return;}
  const {targets,cameras}=data;
  $('notification-telegram').textContent=(targets.telegram_enabled?'Bot enabled':'Bot disabled')+' · '+countLabel(targets.telegram.length,'eligible contact');
  const groups=recipientGroups(targets,watches,pagers);
  const visible=cameraDialog.open?cameras.filter(camera=>camera.id===editingCamera):cameras;
  list.replaceChildren(...visible.map(camera=>cameraAlertRow(camera,groups,expanded.has(camera.id)||focusCamera===camera.id)));
  if(!visible.length)list.textContent=cameraDialog.open?'Camera unavailable.':'Add a camera under More → Cameras.';
  if(cameraDialog.open&&visible.length)cameraRecipientSummary(visible[0]);
  if(focusCamera)list.scrollIntoView({block:'start'});
}
function openNotifications(cameraId=''){
  $('notifications-close').textContent=cameraId?'Back to camera':'Back to Settings';
  $('notification-cameras').replaceChildren();
  notificationsDialog.showModal();notificationsDialog.scrollTop=0;
  refreshNotifications(cameraId);
}
$('notifications-button').onclick=()=>openNotifications();
$('camera-notifications').onclick=()=>openNotifications(editingCamera);
$('notifications-close').onclick=()=>notificationsDialog.close();
$('notifications-refresh').onclick=()=>refreshNotifications();
$('notification-bot').onclick=()=>$('telegram-button').click();
for(const dialog of [watchDialog,$('pagers-dialog'),telegramDialog]){
  dialog.addEventListener('close',()=>{if(notificationsDialog.open)refreshNotifications();});
}
notificationsDialog.addEventListener('close',()=>{
  ruleDrafts.clear();
  if(cameraDialog.open)cameraAction(refreshCameras);
  else recipientDrafts.clear();
});
cameraDialog.addEventListener('close',()=>recipientDrafts.clear());

// Reuse the camera editor's controls and validation. When the camera form is
// already open we return to it instead, leaving even write-only fields intact.
function openNotificationRules(camera,updateSummary){
  const editor=document.querySelector('.camera-rule-editor'),form=$('notification-rules-form');
  const draft=ruleDrafts.get(camera.id),status=$('notification-rules-status');
  $('notification-rules-title').textContent=camera.name;
  const fields=$('notification-rule-fields'),home=editor.parentElement,next=editor.nextSibling;
  fields.append(editor);
  cameraRuleDrafts=draft?.rules||cameraRules(camera).map(rule=>({...rule}));
  showRuleDraft(draft?.index||0);
  status.textContent='';
  rulesDialog.showModal();rulesDialog.scrollTop=0;
  loadCameraPrompts().catch(error=>{status.textContent=error.message;});
  let saved=false;
  rulesDialog.onclose=()=>{
    home.insertBefore(editor,next);
    ruleDrafts.delete(camera.id);
    if(!saved){
      saveRuleDraft();
      if(JSON.stringify(cameraRuleDrafts)!==JSON.stringify(cameraRules(camera))){
        ruleDrafts.set(camera.id,{rules:cameraRuleDrafts,index:editingRuleIndex});
      }
    }
    updateSummary();
  };
  form.onsubmit=async function submitRules(event){
    event.preventDefault();saveRuleDraft();
    const button=form.querySelector('button[type=submit]');
    button.disabled=fields.disabled=true;status.textContent='Saving…';
    try{
      const result=await deviceRequest('/api/cameras/'+camera.id,'PUT',{rules:cameraRuleDrafts});
      Object.assign(camera,result);saved=true;
      if(rulesDialog.open&&form.onsubmit===submitRules)rulesDialog.close();
      else {ruleDrafts.delete(camera.id);updateSummary();}
    }catch(error){status.textContent=error.message;}
    finally{button.disabled=fields.disabled=false;}
  };
}
$('notification-rules-back').onclick=()=>rulesDialog.close();
async function editCamera(camera={}) {
  pushDialogBack(cameraDialog,()=>{
    $('camera-form').hidden=true;$('camera-inspect').hidden=true;editingCamera='';inspectedCamera='';
    $('camera-password').value='';$('camera-preview').removeAttribute('src');resetCameraEvents();
  },true);
  editingCamera=camera.id||''; $('camera-form').hidden=false; $('camera-inspect').hidden=true; inspectedCamera='';resetCameraEvents();
  $('camera-form-title').textContent=editingCamera?'Edit camera':'Add camera';
  for(const [key,value] of Object.entries({name:'',type:'onvif',host:'',port:8000,username:'admin',stream_path:'/live/channel0',prompt:'',trigger:'motion',interval:15,cooldown:120,...camera})){
    const field=$(`camera-${key==='stream_path'?'path':key}`); if(field && ['INPUT','SELECT','TEXTAREA'].includes(field.tagName) && !['password','model','enabled'].includes(key))field.value=value;
  }
  $('camera-password').value=''; $('camera-password').placeholder=camera.password_saved?'Saved password · leave blank to keep it':'';
  $('camera-path-field').hidden=$('camera-type').value!=='rtsp';
  $('camera-motion-sensitivity').value=String(camera.motion_sensitivity??6);updateCameraMotionSensitivity();
  $('camera-motion-ignore-timestamp').checked=camera.motion_ignore_timestamp??true;
  $('camera-model').replaceChildren(new Option('Choose a vision model',''));
  cameraRuleDrafts=cameraRules(camera).map(rule=>({...rule,conditions:(rule.conditions||[]).map(condition=>({...condition}))}));showRuleDraft(0);
  cameraRecipientSummary(camera);
  await loadCameraPrompts();
  const names=Array.from($('model').options, option=>option.value).filter(Boolean);
  const vision=await Promise.all(names.map(async name=>{
    try{const info=await api(`/api/models/capabilities?model=${encodeURIComponent(name)}`);return info.capabilities?.includes('vision')?name:null;}catch{return null;}
  }));
  const models=vision.filter(Boolean);if(camera.model&&!models.includes(camera.model))models.push(camera.model);
  $('camera-model').append(...models.map(name=>new Option(name,name)));$('camera-model').value=camera.model||'';
  $('camera-zones').replaceChildren();(camera.zones||[]).forEach(addCameraZone);
  $('camera-form').scrollIntoView({block:'nearest'});
}
$('camera-type').onchange=()=>{const rtsp=$('camera-type').value==='rtsp';$('camera-path-field').hidden=!rtsp;$('camera-port').value=rtsp?554:8000;};
$('camera-zone-add').onclick=()=>{if($('camera-zones').children.length<8)addCameraZone();};
$('camera-add').onclick=()=>cameraAction(()=>editCamera());
$('camera-cancel').onclick=()=>{leaveDialogView(cameraDialog);$('camera-form').hidden=true;editingCamera='';$('camera-password').value='';};
$('camera-form').onsubmit=event=>{
  event.preventDefault();cameraAction(async()=>{
    saveRuleDraft();
    const body={rules:cameraRuleDrafts};for(const key of ['name','type','host','username','password','model'])body[key]=$(`camera-${key}`).value;
    body.stream_path=$('camera-path').value;
    body.port=Number($('camera-port').value);
    body.motion_sensitivity=Number($('camera-motion-sensitivity').value);
    body.motion_ignore_timestamp=$('camera-motion-ignore-timestamp').checked;
    body.zones=Array.from($('camera-zones').children,row=>{const values=Array.from(row.querySelectorAll('input'),input=>input.value);return {name:values[0],rect:values.slice(1).map(Number)};});
    const saved=await deviceRequest(editingCamera?`/api/cameras/${editingCamera}`:'/api/cameras',editingCamera?'PUT':'POST',body);
    $('camera-password').value='';editingCamera='';await refreshCameras();await inspectCamera(saved.id);
  });
};
async function inspectCamera(id){
  pushDialogBack(cameraDialog,()=>{
    $('camera-form').hidden=true;$('camera-inspect').hidden=true;editingCamera='';inspectedCamera='';
    $('camera-password').value='';$('camera-preview').removeAttribute('src');resetCameraEvents();
  },true);
  resetCameraEvents();inspectedCamera=id;$('camera-form').hidden=true;$('camera-password').value='';$('camera-inspect').hidden=false;
  const camera=cameraRecords.find(item=>item.id===id);
  $('camera-test-rule').replaceChildren(...cameraRules(camera).map(rule=>new Option(rule.name,rule.id)));
  $('camera-test-result').textContent='';$('camera-queue-status').textContent='';$('camera-inspect-title').textContent=camera?.name||'Camera';$('camera-preview').hidden=true;$('camera-preview').removeAttribute('src');
  await refreshCameraEvents();
}
const cameraPhotoDialog=$('camera-photo-dialog');
const cameraPhotoViewport=$('camera-photo-viewport');
const cameraPhotoImage=$('camera-photo-image');
const cameraPhotoDesktop=matchMedia('(min-width: 721px) and (pointer: fine)');
let cameraPhotoRequest=0, cameraPhotoScale=null, cameraPhotoDrag=null, cameraPhotoPan=null, cameraPhotoPinch=null;
let cameraPhotoCameraId='', cameraPhotoEvents=[], cameraPhotoIndex=-1, cameraPhotoMedia='photo';
const cameraVideo=$('camera-event-video');
let cameraVideoURL='',cameraVideoAbort=null;
const cameraRetestDialog=$('camera-retest-dialog');
let cameraRetestEvent=null;
const cameraEventOutcome=event=>event.error?'Error':!event.message?.trim()?'Empty model response':event.notify?'Event matched':'No match';
const cameraEventDescription=event=>{
  const model=event.model||event.debug?.model;
  return [event.error||event.message?.trim()||'The model returned no description.',event.notification_check_error,
    event.video_error,event.prompt_override?`Retest prompt:\n${event.prompt_override}`:'',model?`Model: ${model}`:'']
    .filter(Boolean).join('\n');
};
const cameraEventDebug=event=>{
  const debug=event.debug;
  if(!debug||typeof debug!=='object')return '';
  const lines=[];
  for(const [label,key] of [['Stage','stage'],['Error type','error_type'],['Model','model'],['Notification mode','notification_mode'],
    ['Attempt','attempt'],['Output budget','output_tokens'],['Done','done'],['Stop reason','done_reason'],
    ['Prompt tokens','prompt_tokens'],['Generated tokens','generated_tokens'],['Elapsed seconds','elapsed_seconds'],
    ['Output characters','output_chars'],['Validation error','validation_error'],['Video error','video_error'],
    ['Repetition channel','repetition_channel'],['HTTP status','http_status'],['Timeout seconds','timeout_seconds'],
    ['FFmpeg exit code','exit_code'],['System error number','errno'],['Response bytes','response_bytes'],
    ['Response size limit','limit_bytes'],['FFmpeg stderr','stderr_preview']]){
    if(debug[key]!==undefined&&debug[key]!==null&&debug[key]!=='')lines.push(`${label}: ${debug[key]}`);
  }
  if(debug.unverified_output_preview)lines.push(`Unverified model output:\n${debug.unverified_output_preview}`);
  if(debug.video_debug&&typeof debug.video_debug==='object'){
    const details=Object.entries(debug.video_debug).filter(([,value])=>value!==undefined&&value!==null&&value!=='')
      .map(([key,value])=>`${key}: ${value}`).join('\n');
    if(details)lines.push(`Video diagnostics:\n${details}`);
  }
  return lines.join('\n');
};
const cameraConditionLabels={present:'Is present',absent:'Is absent',changed:'Has changed'};
const cameraConditionResults=(event,includeEvidence=false)=>(event.condition_results||[]).map(item=>
  `${item.prompt} · ${cameraConditionLabels[item.operator]||item.operator} · ${item.state.toLowerCase()} · ${item.matched?'Matched':'No match'}${includeEvidence?`\n${item.observation}`:''}`);
const cameraEventDeliveries=event=>(event.delivery||[]).map(item=>`${item.channel} · ${item.recipient}: ${item.status}`);
function photoFitScale(){
  if(!cameraPhotoImage.naturalWidth||!cameraPhotoImage.naturalHeight)return 1;
  return Math.min(cameraPhotoViewport.clientWidth/cameraPhotoImage.naturalWidth,
    cameraPhotoViewport.clientHeight/cameraPhotoImage.naturalHeight)||1;
}
function renderCameraPhotoZoom(keepCenter=false){
  const usable=!cameraPhotoImage.hidden&&!!cameraPhotoImage.naturalWidth;
  for(const id of ['camera-photo-zoom-out','camera-photo-zoom-in','camera-photo-fit','camera-photo-actual'])$(id).disabled=!usable;
  if(!usable){$('camera-photo-zoom-value').value='Fit';updateCameraPhotoPan();return;}
  const view=cameraPhotoViewport;
  const centerX=(view.scrollLeft+view.clientWidth/2)/Math.max(1,view.scrollWidth);
  const centerY=(view.scrollTop+view.clientHeight/2)/Math.max(1,view.scrollHeight);
  const scale=cameraPhotoScale??photoFitScale();
  cameraPhotoImage.style.width=`${Math.max(1,Math.floor(cameraPhotoImage.naturalWidth*scale))}px`;
  $('camera-photo-zoom-value').value=`${Math.round(scale*100)}%${cameraPhotoScale===null?' · Fit':''}`;
  if(keepCenter){view.scrollLeft=centerX*view.scrollWidth-view.clientWidth/2;view.scrollTop=centerY*view.scrollHeight-view.clientHeight/2;}
  else if(cameraPhotoScale===null){view.scrollLeft=0;view.scrollTop=0;}
  updateCameraPhotoPan();
}
function stopCameraPhotoPan(){
  if(!cameraPhotoPan)return;
  const {id}=cameraPhotoPan;
  cameraPhotoPan=null;
  cameraPhotoViewport.classList.remove('is-panning');
  if(cameraPhotoImage.hasPointerCapture(id))cameraPhotoImage.releasePointerCapture(id);
}
function updateCameraPhotoPan(){
  const view=cameraPhotoViewport;
  const canPan=!cameraPhotoImage.hidden&&!!cameraPhotoImage.naturalWidth&&
    (view.scrollWidth>view.clientWidth||view.scrollHeight>view.clientHeight);
  cameraPhotoImage.classList.toggle('is-pannable',canPan);
  if(!canPan)stopCameraPhotoPan();
}
cameraPhotoImage.addEventListener('dragstart',event=>event.preventDefault());
cameraPhotoImage.addEventListener('pointerdown',event=>{
  if(event.pointerType==='touch'||event.button!==0||cameraPhotoPan||
      !cameraPhotoImage.classList.contains('is-pannable'))return;
  cameraPhotoPan={id:event.pointerId,x:event.clientX,y:event.clientY};
  cameraPhotoViewport.focus({preventScroll:true});
  cameraPhotoImage.setPointerCapture(event.pointerId);
  cameraPhotoViewport.classList.add('is-panning');
  event.preventDefault();
});
cameraPhotoImage.addEventListener('pointermove',event=>{
  if(cameraPhotoPan?.id!==event.pointerId)return;
  cameraPhotoViewport.scrollLeft+=cameraPhotoPan.x-event.clientX;
  cameraPhotoViewport.scrollTop+=cameraPhotoPan.y-event.clientY;
  cameraPhotoPan.x=event.clientX;cameraPhotoPan.y=event.clientY;
});
for(const type of ['pointerup','pointercancel','lostpointercapture'])cameraPhotoImage.addEventListener(type,event=>{
  if(cameraPhotoPan?.id===event.pointerId)stopCameraPhotoPan();
});
function zoomCameraPhoto(factor,anchor=null){
  const fit=photoFitScale();
  cameraPhotoScale=Math.max(Math.min(.05,fit/8),Math.min(Math.max(8,fit*4),(cameraPhotoScale??fit)*factor));
  if(!anchor){renderCameraPhotoZoom(true);return;}
  const before=cameraPhotoImage.getBoundingClientRect();
  const x=(anchor.clientX-before.left)/before.width;
  const y=(anchor.clientY-before.top)/before.height;
  renderCameraPhotoZoom();
  const after=cameraPhotoImage.getBoundingClientRect();
  cameraPhotoViewport.scrollLeft+=after.left+x*after.width-anchor.clientX;
  cameraPhotoViewport.scrollTop+=after.top+y*after.height-anchor.clientY;
}
cameraPhotoImage.addEventListener('wheel',event=>{
  if(!event.deltaY||cameraPhotoImage.hidden||!cameraPhotoImage.naturalWidth)return;
  event.preventDefault();
  const units=event.deltaMode===1?40:event.deltaMode===2?cameraPhotoViewport.clientHeight:1;
  const delta=Math.max(-160,Math.min(160,event.deltaY*units));
  zoomCameraPhoto(Math.exp(-delta/480),event);
},{passive:false});
function cameraPhotoTouchGeometry(touches){
  const first=touches[0],second=touches[1];
  const dx=second.clientX-first.clientX,dy=second.clientY-first.clientY;
  return {distance:Math.hypot(dx,dy),anchor:{clientX:(first.clientX+second.clientX)/2,
    clientY:(first.clientY+second.clientY)/2}};
}
cameraPhotoViewport.addEventListener('touchstart',event=>{
  if(event.touches.length!==2||cameraPhotoImage.hidden||!cameraPhotoImage.naturalWidth)return;
  event.preventDefault();
  cameraPhotoPinch=cameraPhotoTouchGeometry(event.touches);
},{passive:false});
cameraPhotoViewport.addEventListener('touchmove',event=>{
  if(event.touches.length<2||cameraPhotoImage.hidden||!cameraPhotoImage.naturalWidth)return;
  event.preventDefault();
  const current=cameraPhotoTouchGeometry(event.touches);
  if(cameraPhotoPinch&&cameraPhotoPinch.distance>0&&current.distance>0){
    zoomCameraPhoto(current.distance/cameraPhotoPinch.distance,current.anchor);
  }
  cameraPhotoPinch=current;
},{passive:false});
for(const type of ['touchend','touchcancel'])cameraPhotoViewport.addEventListener(type,event=>{
  if(event.touches.length<2)cameraPhotoPinch=null;
},{passive:true});
$('camera-photo-zoom-out').onclick=()=>zoomCameraPhoto(.8);
$('camera-photo-zoom-in').onclick=()=>zoomCameraPhoto(1.25);
$('camera-photo-fit').onclick=()=>{cameraPhotoScale=null;renderCameraPhotoZoom();};
$('camera-photo-actual').onclick=()=>{cameraPhotoScale=1;renderCameraPhotoZoom(true);};
cameraPhotoImage.addEventListener('load',()=>{if(cameraPhotoDialog.open)renderCameraPhotoZoom();});
cameraPhotoImage.addEventListener('error',()=>{if(cameraPhotoDialog.open&&!cameraPhotoImage.hidden){cameraPhotoImage.hidden=true;$('camera-photo-status').textContent='Could not display the photograph.';renderCameraPhotoZoom();}});
function keepPhotoWindowVisible(){
  if(!cameraPhotoDialog.open||!cameraPhotoDesktop.matches)return;
  const rect=cameraPhotoDialog.getBoundingClientRect();
  const left=Math.max(0,Math.min(rect.left,window.innerWidth-rect.width));
  const top=Math.max(0,Math.min(rect.top,window.innerHeight-rect.height));
  if(Math.abs(rect.left-left)>1)cameraPhotoDialog.style.left=`${left}px`;
  if(Math.abs(rect.top-top)>1)cameraPhotoDialog.style.top=`${top}px`;
}
new ResizeObserver(()=>{if(cameraPhotoDialog.open){keepPhotoWindowVisible();renderCameraPhotoZoom();}}).observe(cameraPhotoViewport);
function resetPhotoWindow(){
  for(const property of ['left','top','width','height'])cameraPhotoDialog.style.removeProperty(property);
}
cameraPhotoDesktop.addEventListener('change',()=>{if(cameraPhotoDialog.open){resetPhotoWindow();renderCameraPhotoZoom();}});
window.addEventListener('resize',()=>{if(cameraPhotoDialog.open){keepPhotoWindowVisible();renderCameraPhotoZoom();}});
const cameraPhotoHeader=cameraPhotoDialog.querySelector('.camera-photo-header');
cameraPhotoHeader.addEventListener('pointerdown',event=>{
  if(!cameraPhotoDesktop.matches||event.button!==0||event.target.closest('button'))return;
  const rect=cameraPhotoDialog.getBoundingClientRect();
  cameraPhotoDrag={id:event.pointerId,x:event.clientX-rect.left,y:event.clientY-rect.top};
  cameraPhotoHeader.setPointerCapture(event.pointerId);event.preventDefault();
});
cameraPhotoHeader.addEventListener('pointermove',event=>{
  if(!cameraPhotoDrag||event.pointerId!==cameraPhotoDrag.id)return;
  const rect=cameraPhotoDialog.getBoundingClientRect();
  cameraPhotoDialog.style.left=`${Math.max(0,Math.min(event.clientX-cameraPhotoDrag.x,window.innerWidth-rect.width))}px`;
  cameraPhotoDialog.style.top=`${Math.max(0,Math.min(event.clientY-cameraPhotoDrag.y,window.innerHeight-rect.height))}px`;
});
for(const type of ['pointerup','pointercancel','lostpointercapture'])cameraPhotoHeader.addEventListener(type,event=>{if(cameraPhotoDrag?.id===event.pointerId)cameraPhotoDrag=null;});
function renderCameraPhotoDetails(event){
  cameraPhotoDialog.classList.toggle('camera-event-match',!!event.notify&&!event.error);
  cameraPhotoDialog.classList.toggle('camera-event-no-match',!event.notify&&!event.error);
  $('camera-photo-heading').textContent=new Date((event.captured_at||event.created)*1000).toLocaleString();
  $('camera-photo-description').textContent=cameraEventDescription(event);
  const camera=cameraRecords.find(item=>item.id===cameraPhotoCameraId);
  const fields=[
    ['Camera',camera?.name||'Camera'],
    ['Analysis rule',event.rule_name||'Analysis'],
    ['Result',cameraEventOutcome(event)],
    ['Analysis type',event.test?'Manual test':'Monitoring'],
    ['Motion zones',event.zones?.length?event.zones.join(', '):'—'],
    ...(event.notification_mode==='conditions'?[[`Notification conditions (${event.condition_join==='all'?'AND':'OR'})`,cameraConditionResults(event,true).join('\n\n')]]:event.notification_mode==='always'?[['Notification mode','Always']]:[]),
    ...(event.has_video?[['Motion video',`Saved · ${event.video_duration??15} seconds`],['Audio',event.video_audio_requested?'Requested':'Off']]:[]),
    ...(event.debug?[["Debug details",cameraEventDebug(event)]]:[]),
    ['Notifications',cameraEventDeliveries(event).join('\n')||'None'],
  ];
  if(event.motion_debug){
    const confirmation=event.motion_debug,detector=confirmation.detector||{};
    const exposure=detector.exposure_normalization;
    const zoneSummary=(detector.zones||[]).map(zone=>`${zone.name}: mean ${zone.mean_change}, local ${zone.local_motion?'yes':'no'}`).join('\n');
    fields.splice(5,0,['Motion confirmation',`${confirmation.confirmation_samples||2} consecutive samples · ${confirmation.sample_gap_seconds??'?'}s apart\nSensitivity ${detector.sensitivity??'?'} · local threshold ${detector.local_threshold??'?'} · changed pixels ${detector.changed_pixels_percent??'?'}% · mean change ${detector.mean_change??'?'}${exposure?`\nExposure normalization gain ${exposure.gain}, offset ${exposure.offset}`:''}${zoneSummary?`\n${zoneSummary}`:''}`]);
    if(confirmation.map_png_base64)fields.splice(6,0,['Motion map',{motionMap:confirmation.map_png_base64}]);
  }
  if(event.has_motion_samples)fields.push(['Recent samples',{motionSamples:event.id}]);
  if(event.captured_at&&event.created)fields.splice(2,0,['Analysis recorded',new Date(event.created*1000).toLocaleString()]);
  const metadata=$('camera-photo-metadata');
  metadata.replaceChildren(...fields.flatMap(([label,value])=>{
    const term=document.createElement('dt'),detail=document.createElement('dd');
    term.textContent=label;
    if(value&&typeof value==='object'&&value.motionMap){
      detail.className='camera-motion-map-detail';
      const image=document.createElement('img');image.className='camera-motion-map';
      image.alt='Low-resolution red heatmap of the pixel changes that confirmed motion';
      image.src=`data:image/png;base64,${value.motionMap}`;detail.append(image);
      const caption=document.createElement('small');caption.textContent='Red marks stronger frame-to-frame changes.';detail.append(caption);
    }else if(value&&typeof value==='object'&&value.motionSamples){
      const button=document.createElement('button');button.type='button';button.textContent='Load recent samples';
      button.onclick=async()=>{
        button.disabled=true;button.textContent='Loading samples…';
        try{
          const data=await api(`/api/cameras/${cameraPhotoCameraId}/events/${value.motionSamples}/motion-samples`);
          if(!cameraPhotoDialog.open||cameraPhotoEvents[cameraPhotoIndex]?.id!==value.motionSamples)return;
          const strip=document.createElement('div');strip.className='camera-motion-sample-strip';
          for(const sample of data.samples||[]){
            const card=document.createElement('figure'),image=document.createElement('img'),caption=document.createElement('figcaption');
            image.loading='lazy';image.alt='Camera sample before the motion analysis';
            image.src=`data:image/jpeg;base64,${sample.image_base64}`;
            const time=new Date(sample.captured_at*1000).toLocaleTimeString();
            const detector=sample.detector;
            caption.textContent=detector?`${time} · Δ ${detector.mean_change} · ${detector.changed_pixels_percent}% changed`:`${time} · baseline`;
            card.append(image,caption);strip.append(card);
          }
          detail.replaceChildren(strip);
        }catch(error){button.textContent='Could not load samples';button.title=error.message;button.disabled=false;}
      };
      detail.append(button);
    }else detail.textContent=value;
    return [term,detail];
  }));
  $('camera-photo-details').scrollTop=0;
}
function stopCameraVideo(){
  if(cameraVideoAbort){cameraVideoAbort.abort();cameraVideoAbort=null;}
  if(cameraVideoURL){
    cameraVideo.pause();cameraVideo.removeAttribute('src');cameraVideo.load();
    URL.revokeObjectURL(cameraVideoURL);cameraVideoURL='';
  }
}
async function loadCameraEventPhoto(index,media=cameraPhotoMedia){
  if(index<0||index>=cameraPhotoEvents.length)return;
  cameraPhotoIndex=index;
  const event=cameraPhotoEvents[index],current=++cameraPhotoRequest,status=$('camera-photo-status');
  cameraPhotoMedia=media==='video'&&event.has_video?'video':event.has_image?'photo':'video';
  const videoMode=cameraPhotoMedia==='video';
  stopCameraVideo();
  $('camera-photo-previous').disabled=index===0;
  $('camera-photo-next').disabled=index===cameraPhotoEvents.length-1;
  $('camera-photo-position').value=`${index+1} / ${cameraPhotoEvents.length}`;
  $('camera-media-controls').hidden=!event.has_video;
  $('camera-media-photo').disabled=!event.has_image;
  $('camera-media-photo').setAttribute('aria-pressed',String(!videoMode));
  $('camera-media-video').setAttribute('aria-pressed',String(videoMode));
  $('camera-photo-zoom-controls').hidden=videoMode;
  $('camera-video-viewport').hidden=!videoMode;
  cameraPhotoViewport.hidden=videoMode;
  renderCameraPhotoDetails(event);
  cameraPhotoImage.hidden=true;cameraPhotoImage.removeAttribute('src');cameraPhotoImage.style.removeProperty('width');
  cameraPhotoViewport.scrollLeft=0;cameraPhotoViewport.scrollTop=0;renderCameraPhotoZoom();
  status.textContent=videoMode?'Loading video…':'Loading photograph…';
  try{
    if(videoMode){
      const controller=new AbortController();cameraVideoAbort=controller;
      const response=await fetch(`/api/cameras/${cameraPhotoCameraId}/events/${event.id}/video`,{
        headers:authHeaders(),signal:controller.signal,cache:'no-store'});
      if(!response.ok)throw new Error('Could not load the recorded video.');
      const blob=await response.blob();
      if(current!==cameraPhotoRequest||!cameraPhotoDialog.open)return;
      cameraVideoAbort=null;
      cameraVideoURL=URL.createObjectURL(blob);cameraVideo.src=cameraVideoURL;
      status.textContent='';cameraVideo.play().catch(()=>{});
    }else{
      const data=await api(`/api/cameras/${cameraPhotoCameraId}/events/${event.id}/image`);
      if(current!==cameraPhotoRequest||!cameraPhotoDialog.open)return;
      cameraPhotoImage.hidden=false;cameraPhotoImage.src=data.image;status.textContent='';
    }
  }catch(error){if(current===cameraPhotoRequest&&cameraPhotoDialog.open)status.textContent=error.message;}
}
cameraVideo.addEventListener('error',()=>{
  if(cameraPhotoDialog.open&&cameraPhotoMedia==='video'&&cameraVideoURL)
    $('camera-photo-status').textContent='Could not play the recorded video.';
});
function showCameraEventPhoto(cameraId,event,events,media='photo'){
  cameraPhotoCameraId=cameraId;
  cameraPhotoEvents=events.filter(item=>item.has_image||item.has_video);
  cameraPhotoScale=null;resetPhotoWindow();
  cameraPhotoDialog.showModal();
  loadCameraEventPhoto(cameraPhotoEvents.findIndex(item=>item.id===event.id),media);
}
$('camera-media-photo').onclick=()=>loadCameraEventPhoto(cameraPhotoIndex,'photo');
$('camera-media-video').onclick=()=>loadCameraEventPhoto(cameraPhotoIndex,'video');
$('camera-photo-previous').onclick=()=>loadCameraEventPhoto(cameraPhotoIndex-1);
$('camera-photo-next').onclick=()=>loadCameraEventPhoto(cameraPhotoIndex+1);
cameraPhotoDialog.addEventListener('keydown',event=>{
  if(event.target.closest('#camera-video-viewport'))return;
  if(event.target===cameraPhotoViewport&&cameraPhotoViewport.scrollWidth>cameraPhotoViewport.clientWidth)return;
  if(event.key==='ArrowLeft'||event.key==='ArrowRight'){
    event.preventDefault();
    loadCameraEventPhoto(cameraPhotoIndex+(event.key==='ArrowLeft'?-1:1));
  }
});
$('camera-photo-close').onclick=()=>cameraPhotoDialog.close();
cameraPhotoDialog.addEventListener('close',()=>{
  stopCameraVideo();stopCameraPhotoPan();cameraPhotoRequest++;cameraPhotoDrag=null;cameraPhotoCameraId='';cameraPhotoEvents=[];cameraPhotoIndex=-1;
  cameraPhotoImage.hidden=true;cameraPhotoImage.removeAttribute('src');
});
const cameraThumbnailObserver=new IntersectionObserver(entries=>{
  for(const entry of entries){
    if(!entry.isIntersecting)continue;
    const image=entry.target;
    cameraThumbnailObserver.unobserve(image);
    const cameraId=image.dataset.camera,eventId=image.dataset.event;
    if(!image.isConnected||cameraId!==inspectedCamera)continue;
    const key=`${cameraId}/${eventId}`;
    if(!cameraThumbnailCache.has(key)){
      const pending=api(`/api/cameras/${cameraId}/events/${eventId}/image?thumbnail=1`).then(data=>data.image);
      cameraThumbnailCache.set(key,pending);
      pending.catch(()=>{if(cameraThumbnailCache.get(key)===pending)cameraThumbnailCache.delete(key);});
    }
    cameraThumbnailCache.get(key).then(src=>{if(image.isConnected)image.src=src;})
      .catch(()=>{if(image.isConnected)image.alt='Preview unavailable';});
  }
},{root:cameraDialog,rootMargin:'160px'});
function updateCameraEventSelection(){
  const total=cameraEvents.length,selected=selectedCameraEvents.size;
  $('camera-events-select').textContent=selectingCameraEvents?'Done':'Select';
  $('camera-events-select').setAttribute('aria-pressed',String(selectingCameraEvents));
  $('camera-events-select').disabled=deletingCameraEvents;
  $('camera-events-selection').hidden=!selectingCameraEvents;
  $('camera-events-selected-count').textContent=`${selected} selected`;
  $('camera-events-select-all').checked=total>0&&selected===total;
  $('camera-events-select-all').indeterminate=selected>0&&selected<total;
  $('camera-events-select-all').disabled=deletingCameraEvents||!total;
  $('camera-events-delete-selected').disabled=deletingCameraEvents||!selected;
  $('camera-events-delete-all').disabled=deletingCameraEvents||!total;
  document.querySelectorAll('.camera-event-checkbox').forEach(box=>box.disabled=deletingCameraEvents);
}
function resetCameraEvents(){
  cameraHistoryRequest++;
  cameraEvents=[];selectingCameraEvents=false;selectedCameraEvents.clear();
  cameraThumbnailObserver.disconnect();cameraThumbnailCache.clear();
  $('camera-events').replaceChildren();$('camera-events-status').textContent='';
  updateCameraEventSelection();
}
function openCameraRetest(event){
  const camera=cameraRecords.find(item=>item.id===inspectedCamera);
  if(!camera||!event.has_image)return;
  cameraRetestEvent=event;
  const rules=cameraRules(camera);
  const preferred=rules.some(rule=>rule.id===(event.rule_id||'default'))?(event.rule_id||'default'):rules[0]?.id;
  $('camera-retest-rule').replaceChildren(...rules.map(rule=>new Option(rule.name,rule.id)));
  $('camera-retest-rule').value=preferred||'';
  const selected=rules.find(rule=>rule.id===preferred);
  $('camera-retest-prompt').value=selected?.prompt||'';
  $('camera-retest-status').textContent=`Saved photo from ${new Date((event.captured_at||event.created)*1000).toLocaleString()}`;
  cameraRetestDialog.showModal();
}
function renderCameraEvents(){
  cameraThumbnailObserver.disconnect();
  const id=inspectedCamera,events=cameraEvents;
  const rows=events.map(event=>{
    const title=`${new Date((event.captured_at||event.created)*1000).toLocaleString()} · ${event.rule_name?`${event.rule_name} · `:''}${event.retest_of?'Retest · ':event.test?'Test · ':''}${cameraEventOutcome(event)}${processorMetric(event)}`;
    const open=()=>showCameraEventPhoto(id,event,events);
    const detail=[cameraEventDescription(event), ...cameraConditionResults(event), ...cameraEventDeliveries(event)].filter(Boolean).join('\n');
    const actions=[];
    if(event.has_video)actions.push(deviceButton('Play video',()=>showCameraEventPhoto(id,event,events,'video')));
    if(event.has_image)actions.push(deviceButton('Retest with new prompt',()=>openCameraRetest(event)));
    const row=deviceRow(title,detail,actions);
    row.classList.add('camera-event-row');
    row.classList.add(event.error?'camera-event-error':event.notify?'camera-event-match':'camera-event-no-match');
    if(event.has_image){
      const thumb=document.createElement('button');thumb.type='button';thumb.className='camera-event-thumbnail';
      thumb.setAttribute('aria-label',`Show photo from ${title}`);thumb.onclick=open;
      const image=document.createElement('img');image.alt='Photo preview';image.dataset.camera=id;image.dataset.event=event.id;
      thumb.append(image);row.prepend(thumb);row.classList.add('has-thumbnail');
    }
    if(selectingCameraEvents){
      const box=document.createElement('input');box.type='checkbox';box.className='camera-event-checkbox';
      box.checked=selectedCameraEvents.has(event.id);box.setAttribute('aria-label',`Select event from ${title}`);
      box.onchange=()=>{
        if(box.checked)selectedCameraEvents.add(event.id);else selectedCameraEvents.delete(event.id);
        row.classList.toggle('checked',box.checked);updateCameraEventSelection();
      };
      row.prepend(box);row.classList.add('selecting');row.classList.toggle('checked',box.checked);
    }
    return row;
  });
  $('camera-events').replaceChildren(...rows);
  if(!rows.length)$('camera-events').textContent='No events yet.';
  $('camera-events').querySelectorAll('.camera-event-thumbnail img').forEach(image=>cameraThumbnailObserver.observe(image));
  updateCameraEventSelection();
}
async function refreshCameraEvents(){
  const id=inspectedCamera;if(!id||!cameraDialog.open||deletingCameraEvents)return;
  const request=++cameraHistoryRequest;
  const data=await api(`/api/cameras/${id}/events`);if(id!==inspectedCamera||request!==cameraHistoryRequest)return;
  const ruleId=$('camera-test-rule').value;
  $('camera-analyze').disabled=(data.test_rules||[]).includes(ruleId);$('cameras-status').textContent=data.status;
  $('camera-queue-status').textContent=[data.queued?`${data.queued} analysis job${data.queued===1?'':'s'} queued`:'',data.recording?'Recording motion video…':''].filter(Boolean).join(' · ');
  const latestTest=data.events.find(event=>event.test&&(event.rule_id||'default')===ruleId);
  $('camera-test-result').textContent=(data.test_rules||[]).includes(ruleId)?(data.active_rule===ruleId&&data.active_test?data.status:'Test analysis queued'):
    latestTest?`Latest test · ${new Date((latestTest.captured_at||latestTest.created)*1000).toLocaleString()} · ${cameraEventOutcome(latestTest)}\n${[cameraEventDescription(latestTest),...cameraConditionResults(latestTest)].join('\n')}`:'';
  const changed=JSON.stringify(data.events)!==JSON.stringify(cameraEvents);
  const present=new Set(data.events.map(event=>event.id));
  selectedCameraEvents=new Set([...selectedCameraEvents].filter(eventId=>present.has(eventId)));
  for(const key of cameraThumbnailCache.keys())if(!present.has(Number(key.split('/').pop())))cameraThumbnailCache.delete(key);
  cameraEvents=data.events;
  if(changed||!$('camera-events').childNodes.length)renderCameraEvents();
}
$('camera-events-select').onclick=()=>{
  selectingCameraEvents=!selectingCameraEvents;selectedCameraEvents.clear();$('camera-events-status').textContent='';renderCameraEvents();
};
$('camera-events-select-all').onchange=event=>{
  selectedCameraEvents=event.target.checked?new Set(cameraEvents.map(item=>item.id)):new Set();renderCameraEvents();
};
async function deleteCameraHistory(all=false){
  const id=inspectedCamera;
  if(!id||deletingCameraEvents)return;
  const count=all?cameraEvents.length:selectedCameraEvents.size;
  if(!count||!confirm(`Delete ${all?'all':'the selected'} ${count} camera event${count===1?'':'s'} and their saved photos and videos? This cannot be undone.`))return;
  const body=all?{all:true}:{ids:[...selectedCameraEvents]};
  deletingCameraEvents=true;cameraHistoryRequest++;updateCameraEventSelection();
  $('camera-events-status').textContent='Deleting events…';
  try{
    const result=await deviceRequest(`/api/cameras/${id}/events`,'DELETE',body);
    if(id===inspectedCamera){
      const removed=new Set(result.deleted);
      cameraEvents=cameraEvents.filter(event=>!removed.has(event.id));
      selectedCameraEvents.clear();
      for(const eventId of removed)cameraThumbnailCache.delete(`${id}/${eventId}`);
      renderCameraEvents();
      $('camera-events-status').textContent=`Deleted ${result.deleted.length} event${result.deleted.length===1?'':'s'}.`;
    }
  }catch(error){if(id===inspectedCamera)$('camera-events-status').textContent=error.message;}
  finally{
    deletingCameraEvents=false;updateCameraEventSelection();
    if(inspectedCamera)await cameraAction(refreshCameraEvents);
  }
}
$('camera-events-delete-selected').onclick=()=>deleteCameraHistory();
$('camera-events-delete-all').onclick=()=>deleteCameraHistory(true);
$('camera-snapshot').onclick=()=>cameraAction(async()=>{
  const button=$('camera-snapshot');button.disabled=true;try{const id=inspectedCamera;$('cameras-status').textContent='Capturing…';const data=await deviceRequest(`/api/cameras/${id}/snapshot`,'POST');if(id===inspectedCamera){$('camera-preview').src=data.image;$('camera-preview').hidden=false;$('cameras-status').textContent='Snapshot captured.';}}finally{button.disabled=false;}
});
$('camera-analyze').onclick=()=>cameraAction(async()=>{
  $('camera-analyze').disabled=true;$('camera-test-result').textContent='Requesting test analysis…';
  try{await deviceRequest(`/api/cameras/${inspectedCamera}/analyze`,'POST',{rule_id:$('camera-test-rule').value});await refreshCameraEvents();}
  catch(error){$('camera-analyze').disabled=false;$('camera-test-result').textContent=error.message;throw error;}
});
$('camera-retest-rule').onchange=()=>{
  const camera=cameraRecords.find(item=>item.id===inspectedCamera);
  const rule=cameraRules(camera||{}).find(item=>item.id===$('camera-retest-rule').value);
  if(rule)$('camera-retest-prompt').value=rule.prompt||'';
};
$('camera-retest-cancel').onclick=()=>cameraRetestDialog.close();
$('camera-retest-form').onsubmit=async event=>{
  event.preventDefault();
  const source=cameraRetestEvent,id=inspectedCamera;
  if(!source||!id)return;
  const submit=$('camera-retest-submit');submit.disabled=true;
  $('camera-retest-status').textContent='Retesting saved photo…';
  try{
    await deviceRequest(`/api/cameras/${id}/events/${source.id}/retest`,'POST',{
      rule_id:$('camera-retest-rule').value,prompt:$('camera-retest-prompt').value
    });
    cameraRetestDialog.close();
    if(id===inspectedCamera){$('camera-events-status').textContent='Retest queued. No notification will be sent.';await refreshCameraEvents();}
  }catch(error){$('camera-retest-status').textContent=error.message;}
  finally{submit.disabled=false;}
};
$('camera-test-rule').onchange=()=>cameraAction(refreshCameraEvents);
$('camera-events-refresh').onclick=()=>cameraAction(refreshCameraEvents);
$('camera-refresh').onclick=()=>cameraAction(refreshCameras);
$('cameras-button').onclick=()=>{setHistoryMenu(false);cameraDialog.showModal();cameraAction(refreshCameras);cameraHistoryTimer=setInterval(()=>{if(inspectedCamera)cameraAction(refreshCameraEvents);},5000);};
$('cameras-close').onclick=()=>cameraDialog.close();
cameraDialog.addEventListener('close',()=>{clearInterval(cameraHistoryTimer);cameraHistoryTimer=null;inspectedCamera='';resetCameraEvents();editingCamera='';$('camera-form').hidden=true;$('camera-inspect').hidden=true;$('camera-password').value='';$('camera-preview').removeAttribute('src');});

async function refreshWatches(){
  const data=await api('/api/watches');watchRecords=data.watches;$('watches-status').textContent=`${watchRecords.length} saved watch${watchRecords.length===1?'':'es'}`;
  $('watch-list').replaceChildren(...watchRecords.map(watch=>deviceRow(watch.name,`${watch.address} · Amazfit Bip · ${watch.connected==null?'Connection unknown':watch.connected?'Connected':'Disconnected'}${watch.default?' · Default':''}${watch.completion_alerts?' · Completion alerts':''}`,[
    deviceButton('Test notification',()=>watchAction(async()=>{await deviceRequest(`/api/watches/${watch.id}/test`,'POST');$('watches-status').textContent='Test notification delivered.';})),
    deviceButton('Edit / rename',()=>editWatch(watch)),deviceButton('Delete',()=>watchAction(async()=>{if(!confirm(`Delete ${watch.name}?`))return;await deviceRequest(`/api/watches/${watch.id}`,'DELETE');if(editingWatch===watch.id){leaveDialogView(watchDialog);$('watch-form').hidden=true;editingWatch='';}await refreshWatches();}),'danger')])));
}
function editWatch(watch={}){
  pushDialogBack(watchDialog,()=>{$('watch-form').hidden=true;$('watch-key').value='';editingWatch='';},true);
  editingWatch=watch.id||'';$('watch-form').hidden=false;$('watch-form-title').textContent=editingWatch?'Edit watch':'Add watch';
  $('watch-name').value=watch.name||'';$('watch-type').value=watch.type||'bip';$('watch-address').value=watch.address||'';$('watch-key').value='';$('watch-key').placeholder=watch.key_saved?'Saved key file · leave blank to keep it':'Path to your 16-byte key';
  $('watch-default').checked=watch.default??!watchRecords.length;$('watch-completion').checked=!!watch.completion_alerts;
}
$('watch-add').onclick=()=>editWatch();$('watch-cancel').onclick=()=>{leaveDialogView(watchDialog);$('watch-form').hidden=true;$('watch-key').value='';editingWatch='';};
$('watch-form').onsubmit=event=>{event.preventDefault();watchAction(async()=>{
  await deviceRequest(editingWatch?`/api/watches/${editingWatch}`:'/api/watches',editingWatch?'PUT':'POST',{
    name:$('watch-name').value,type:$('watch-type').value,address:$('watch-address').value,key_path:$('watch-key').value,default:$('watch-default').checked,completion_alerts:$('watch-completion').checked});
  leaveDialogView(watchDialog);$('watch-form').hidden=true;$('watch-key').value='';editingWatch='';await refreshWatches();
});};
$('watches-button').onclick=()=>{watchDialog.showModal();watchAction(refreshWatches);};
$('watches-close').onclick=()=>watchDialog.close();watchDialog.addEventListener('close',()=>{$('watch-form').hidden=true;$('watch-key').value='';editingWatch='';});

// POCSAG management stays local. Never submit a test from a form's Enter key.
{
  const dialog=$('pagers-dialog'), root='/api/pagers', txPath=root+'/transmitter';
  const status=text=>{$('pagers-status').textContent=text;};
  let saved, hostKey, editingId, timer;
  const mhz=hz=>hz/1e6+' MHz';
  function action(button,run){
    return async event=>{
      event?.preventDefault();
      button.disabled=true;
      status('');
      try{await run();}catch(error){status(error.message);}
      finally{button.disabled=false;}
    };
  }
  function connection(info){
    const parts=[info.connected?'Connected':info.error?'Disconnected':'Not checked'];
    if(info.modem)parts.push(info.modem);
    if(info.pocsag!=null)parts.push('POCSAG '+(info.pocsag?'available':'unavailable'));
    if(info.frequency_hz)parts.push(mhz(info.frequency_hz));
    if(info.error)parts.push(info.error);
    $('tx-connection').textContent=parts.join(' · ');
  }
  function showKey(key){
    $('tx-generate').hidden=!!key;
    $('tx-public').hidden=!key;
    $('tx-public').value=key;
  }
  function pin(key,hash){
    hostKey=key||'';
    $('tx-pin').textContent=key?'Host fingerprint · '+hash:'Host key unverified. Transmission blocked.';
  }
  function editTransmitter(){
    const tx=saved.transmitter||{port:22};
    for(const key of ['name','host','port','username','callsign'])$('tx-'+key).value=tx[key]??'';
    $('tx-frequency').value=tx.frequency_hz?tx.frequency_hz/1e6:'';
    pin(tx.host_key,saved.fingerprint);
    $('tx-form').hidden=false;
  }
  function showCompletionOptions(){
    $('pager-completion-options').hidden=!$('pager-completion').checked;
    $('pager-completion-note').textContent=$('pager-completion-mode').value==='reply'
      ?'Public radio · Anyone in range can read web and Telegram replies and the last dialogue answer. Long replies end in ... within 160 ASCII characters including the callsign.'
      :'Sends a short status such as OLLAMA REPLY READY. Reply text stays off the air.';
  }
  $('pager-completion').onchange=showCompletionOptions;
  $('pager-completion-mode').onchange=showCompletionOptions;
  function editPager(pager={}){
    editingId=pager.id;
    $('pager-heading').textContent=editingId?'Edit pager':'New pager';
    $('pager-form').hidden=false;
    $('pager-name').value=pager.name||'';
    $('pager-ric').value=pager.ric||'';
    $('pager-enabled').checked=pager.enabled??true;
    $('pager-completion').checked=!!pager.completion_alerts;
    $('pager-completion-mode').value=pager.completion_mode||'notice';
    showCompletionOptions();
    $('pager-name').focus();
  }
  function receiptText(result){
    return result?'Last page · '+result.status+(result.error?' · '+result.error:''):'';
  }
  function renderPager(pager){
    const path=root+'/'+pager.id,tx=saved.transmitter;
    const receipt=document.createElement('small');
    receipt.textContent=receiptText(saved.deliveries.find(item=>item.recipient===pager.id));
    const row=deviceRow(pager.name,'RIC '+pager.ric+' · Alphanumeric · '+(pager.enabled?'Enabled':'Disabled')+
      (pager.completion_alerts?(pager.completion_mode==='reply'?' · Reply text':' · Notification only'):''),[
      deviceButton('Edit',()=>editPager(pager)),
      deviceButton(pager.enabled?'Disable':'Enable',()=>change(path,'PUT',{enabled:!pager.enabled})),
      deviceButton('Delete',async()=>{
        if(confirm('Delete '+pager.name+' and remove it from camera destinations?'))await change(path,'DELETE');
      },'danger')]);
    const label=document.createElement('label'),message=document.createElement('input');
    message.value='OLLAMA TEST';message.maxLength=160;
    label.append('Test message',message);
    const send=deviceButton('Send test page',async()=>{
      if(!message.value.trim()){status('Enter a test message.');return;}
      if(!confirm('Transmit publicly on '+mhz(tx.frequency_hz)+' to '+pager.name+' (RIC '+pager.ric+')?\n'+
          tx.callsign+' '+message.value+'\nASCII, shortened to 160 characters.'))return;
      try{
        const result=await deviceRequest(path+'/test','POST',{confirm:true,message:message.value,ric:pager.ric});
        receipt.textContent=receiptText(result);
        const poll=async()=>{
          if(!dialog.open||!row.isConnected)return;
          try{
            const data=await api(root),delivery=data.deliveries.find(item=>item.id===result.ticket);
            receipt.textContent=receiptText(delivery)||'Result unavailable. Check the receiver.';
            connection(data.connection);
            if(delivery?.status==='queued')timer=setTimeout(poll,1200);
          }catch(error){status(error.message);}
        };
        timer=setTimeout(poll,800);
      }catch(error){receipt.textContent=error.message;}
    });
    send.disabled=!pager.enabled||!tx?.enabled||!tx.host_key||!saved.public_key;
    const controls=document.createElement('div');controls.className='device-actions';controls.append(send,receipt);
    row.append(label,controls);
    return row;
  }
  async function refresh(){
    saved=await api(root);
    const tx=saved.transmitter;
    $('pager-controls').hidden=false;
    $('tx-title').textContent=tx?tx.name+' · '+(tx.enabled?'Enabled':'Disabled'):'Set up a transmitter';
    $('tx-details').textContent=tx?[tx.callsign,tx.host,mhz(tx.frequency_hz),'SSH · Local RF via MMDVM-Host',
      tx.host_key?'Host pinned':'Host verification required'].join(' · '):'';
    $('tx-toggle').hidden=$('tx-check').hidden=!tx;
    $('tx-toggle').textContent=tx?.enabled?'Disable':'Enable';
    $('tx-form').hidden=true;
    if(!tx)editTransmitter();
    connection(saved.connection);showKey(saved.public_key);
    $('pager-list').replaceChildren(...saved.pagers.map(renderPager));
    if(!saved.pagers.length)$('pager-list').textContent='No receivers yet.';
  }
  async function change(path,method,body){
    try{
      await deviceRequest(path,method,body);
      $('pager-form').hidden=true;
      await refresh();status(method==='DELETE'?'Pager deleted.':'Saved.');
    }catch(error){status(error.message);}
  }
  $('pagers-button').onclick=action($('pagers-button'),async()=>{
    $('pager-controls').hidden=true;
    $('pager-form').hidden=true;
    dialog.showModal();status('Loading…');await refresh();status('');
  });
  $('pagers-close').onclick=()=>dialog.close();
  dialog.onclose=()=>clearTimeout(timer);
  $('tx-edit').onclick=editTransmitter;
  $('tx-cancel').onclick=()=>{$('tx-form').hidden=true;};
  $('tx-toggle').onclick=action($('tx-toggle'),()=>change(txPath,'PUT',{enabled:!saved.transmitter.enabled}));
  $('tx-check').onclick=action($('tx-check'),async()=>{
    status('Checking saved settings without transmitting…');
    connection(await deviceRequest(txPath+'/check','POST'));status('');
  });
  $('tx-host').oninput=$('tx-port').oninput=()=>pin('');
  $('tx-scan').onclick=action($('tx-scan'),async()=>{
    const host=$('tx-host').value.trim(),port=Number($('tx-port').value);
    const found=await deviceRequest(txPath+'/scan','POST',{host,port});
    if(host!==$('tx-host').value.trim()||port!==Number($('tx-port').value))return;
    if(confirm('Compare this fingerprint with the Pi console or another trusted source.\n'+found.fingerprint+
        '\nDoes it match '+host+'? Save the transmitter to pin it.'))pin(found.host_key,found.fingerprint);
  });
  $('tx-generate').onclick=action($('tx-generate'),async()=>{
    saved.public_key=(await deviceRequest(txPath+'/key','POST')).public_key;
    showKey(saved.public_key);
    if(saved.pagers.length)$('pager-list').replaceChildren(...saved.pagers.map(renderPager));
  });
  $('tx-form').onsubmit=action($('tx-form').querySelector('[type=submit]'),()=>change(txPath,'PUT',{
    name:$('tx-name').value,host:$('tx-host').value.trim(),port:Number($('tx-port').value),
    username:$('tx-username').value,callsign:$('tx-callsign').value,host_key:hostKey,
    frequency_hz:Math.round(Number($('tx-frequency').value)*1e6),enabled:saved.transmitter?.enabled??false
  }));
  $('pager-add').onclick=()=>editPager();
  $('pager-cancel').onclick=()=>{$('pager-form').hidden=true;};
  $('pager-form').onsubmit=action($('pager-form').querySelector('[type=submit]'),()=>change(
    editingId?root+'/'+editingId:root,editingId?'PUT':'POST',{
      name:$('pager-name').value,ric:Number($('pager-ric').value),enabled:$('pager-enabled').checked,
      completion_alerts:$('pager-completion').checked,completion_mode:$('pager-completion-mode').value
    }));
}
