/* Native InkView client. All graphics/state changes stay on the UI thread. */
#include <inkview.h>
#include <curl/curl.h>
#include <pthread.h>
#include <errno.h>
#include "network.h"
#include "client_settings.h"

#ifndef CONFIG
#define CONFIG "/mnt/ext1/system/config/ollama-chat.json"
#endif
#define ROW row_height
#define MAX_PAGES 4096
#define MENU_PAGE 6
#define MENU_CAPACITY 25

enum { CONFIGURE=1, HISTORY, OPEN, CREATE, MODEL, SEND, RESUME, STOP, CONTEXT, THINK, REMOVE_CHAT, SELECT_BRANCH, REMOVE_ATTEMPT };
enum { PARAMETERS=20, ATTEMPTS, ATTEMPT_ACTIONS, CONFIRM_DELETE_CHAT, CONFIRM_DELETE_ATTEMPT, TEXT_ACTIONS };
static char server[512], token[4097], chat_id[512], model[256], generation[80];
static char draft[20001], server_edit[512], token_edit[4097], last_chat[512];
static char notice[512] = "Set your computer's address in Connection.";
static int connected, busy, hidden, modal, dirty=1, pending_stop, recovery;
static int thinking_mode, gpu, coding, page, page_count=1, follow=1, menu_mode, menu_offset, menu_total;
static int pending_ui, busy_kind;
static int menu_x, menu_y, menu_w, menu_h, menu_row, menu_count;
static int router_disabled, router_override, editing_turn=-1, selected_turn=-1, send_consumes_draft;
static int setting_field, context_used, context_estimated, tool_iterations_explicit;
static char setting_input[80], edit_key[80], new_chat_name[81];
static ClientSettings parameters;
static int display_ready, full_repaint=1, startup_connect;
static int refresh_count, context_tokens=4096, retry_index=-1;
static char retry_key[80], pending_model[256];
static cJSON *configuration, *history, *chat;
static Stream stream;
static char *text, *live_prompt;
static int selection_active, selection_dragging;
static size_t selection_anchor,selection_end;
static char *copied_text;
static size_t page_starts[MAX_PAGES];
static int body_y, body_h, screen_w, screen_h, origin_x, origin_y, row_height=76;
static ifont *font, *small;
static imenu menu[MENU_CAPACITY];
static char menu_labels[MENU_CAPACITY][256];
static pthread_mutex_t result_lock = PTHREAD_MUTEX_INITIALIZER;
static Request *result;
static time_t next_network, last_draw, wifi_retry_after;
static void render(int full);
static void tick(void);
static void start_request(int kind, const char *method, const char *path, cJSON *body);
static void open_chat(const char *id);
static void open_menu(int mode, int offset);
static void rebuild(void);
static void request_send(int retry);
static int idle_settings(void){
    if(generation[0]||recovery||(busy&&busy_kind==SEND)){snprintf(notice,sizeof(notice),"Wait for this request to finish before changing settings.");dirty=1;return 0;}
    return 1;
}
static void display_log(const char *phase) {
    char path[1024];snprintf(path,sizeof(path),"%s.display.log",CONFIG);
    int fd=open(path,O_WRONLY|O_APPEND|O_CREAT|O_NOFOLLOW,0600);if(fd<0)return;
    struct stat info;if(!fstat(fd,&info)&&info.st_size>65536){if(ftruncate(fd,0)){close(fd);return;}}
    int x,y,w,h;GetClip(&x,&y,&w,&h);icanvas *c=GetCanvas();
    char line[640];
    int n=snprintf(line,sizeof(line),"v1.8 t=%ld phase=%s screen=%dx%d canvas=%dx%d stride=%d depth=%d clip=%d,%d,%d,%d orientation=%d global=%d fonts=%d,%d ready=%d hidden=%d modal=%d\n",
        (long)time(NULL),phase,ScreenWidth(),ScreenHeight(),c?c->width:0,c?c->height:0,
        c?c->scanline:0,c?c->depth:0,x,y,w,h,GetOrientation(),GetGlobalOrientation(),
        font?font->height:0,small?small->height:0,display_ready,hidden,modal);
    if(n>0){size_t count=(size_t)n<sizeof(line)?(size_t)n:sizeof(line)-1;ssize_t ignored=write(fd,line,count);(void)ignored;}
    close(fd);
}
static int connect_wifi(void) {
    /* Native dialogs run a nested event loop. Do not repaint this application's
       view in response to their show/focus events until the dialog returns. */
    modal=1;display_log("wifi_before");NetConnect(NULL);modal=0;
    SetPanelType(0);display_log("wifi_after");full_repaint=dirty=1;
    int state=QueryNetwork();return state>=0&&(state&NET_WIFIREADY)!=0;
}
static int ensure_wifi(void){
    int state=QueryNetwork();
    if(state>=0&&(state&NET_WIFIREADY)){wifi_retry_after=0;return 1;}
    if(time(NULL)<wifi_retry_after)return 0;
    wifi_retry_after=time(NULL)+15; /* Bound automatic prompts after a cancellation. */
    if(connect_wifi()){wifi_retry_after=0;return 1;}
    snprintf(notice,sizeof(notice),"Wi-Fi unavailable. Tap the round arrow to reconnect; your draft is retained.");dirty=1;
    return 0;
}
static void status_text(const char *s) { snprintf(notice,sizeof(notice),"%s",s); dirty=1; }
static int is_generating(void) { return generation[0] || recovery || (busy && busy_kind==SEND); }
static cJSON *object(void) { return cJSON_CreateObject(); }
static void string(cJSON *o,const char *k,const char *v) { cJSON_AddStringToObject(o,k,v); }
static void boolean(cJSON *o,const char *k,int v) { cJSON_AddBoolToObject(o,k,v); }
static void path_for(char *out,size_t n,const char *suffix) {
    char *encoded=url_component(chat_id);
    snprintf(out,n,"/api/chats/%s%s",encoded?encoded:"",suffix);free(encoded);
}
static void reset_view(void) {
    selection_active=selection_dragging=0;
    free(live_prompt);live_prompt=NULL;
    stream_reset(&stream); generation[0]=0; retry_key[0]=0; retry_index=-1;
    page=0;follow=1;recovery=0;
}
static void save_settings(void) {
    cJSON *o=object();string(o,"server",server);string(o,"token",token);string(o,"last_chat",chat_id);
    boolean(o,"router_disabled",router_disabled);boolean(o,"router_override",router_override);boolean(o,"tool_iterations_explicit",tool_iterations_explicit);cJSON_AddItemToObject(o,"generation_settings",settings_json(&parameters));
    char *serialized=cJSON_PrintUnformatted(o);cJSON_Delete(o);
    if(!serialized){status_text("Could not save settings.");return;}
    char temporary[256];snprintf(temporary,sizeof(temporary),"%s.tmp.%ld",CONFIG,(long)getpid());
    int fd=open(temporary,O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW,0600);
    int ok=fd>=0;
    if(ok){size_t n=strlen(serialized),off=0;while(off<n){ssize_t w=write(fd,serialized+off,n-off);if(w<=0){ok=0;break;}off+=(size_t)w;}if(fsync(fd))ok=0;if(close(fd))ok=0;}
    if(ok&&rename(temporary,CONFIG)==0){}else{unlink(temporary);status_text("Settings could not be saved to internal storage.");}
    memset(serialized,0,strlen(serialized));free(serialized);
}
static void load_settings(void) {
    int fd=open(CONFIG,O_RDONLY|O_NOFOLLOW);if(fd<0)return;
    char b[16384];ssize_t n=read(fd,b,sizeof(b)-1);close(fd);if(n<=0)return;b[n]=0;
    cJSON *o=cJSON_Parse(b);if(!o)return;
    const char *s=json_string(o,"server");
    if(normalize_server(s,server,sizeof(server))){snprintf(token,sizeof(token),"%s",json_string(o,"token"));snprintf(last_chat,sizeof(last_chat),"%s",json_string(o,"last_chat"));}
    router_disabled=json_bool(o,"router_disabled");router_override=json_bool(o,"router_override");tool_iterations_explicit=json_bool(o,"tool_iterations_explicit");settings_restore(&parameters,cJSON_GetObjectItemCaseSensitive(o,"generation_settings"));
    cJSON_Delete(o);memset(b,0,sizeof(b));
}
static void *worker(void *p) {
    Request *r=p;network_perform(r);
    pthread_mutex_lock(&result_lock);result=r;pthread_mutex_unlock(&result_lock);
    return NULL;
}
static void start_request(int kind,const char *method,const char *path,cJSON *body) {
    if(busy){cJSON_Delete(body);return;}
    /* Reserve the slot while firmware runs its nested connection dialog. No
       request, including a POST, has been sent if connection setup fails. */
    busy=1;busy_kind=kind;
    if(kind==SEND)wifi_retry_after=0;
    if(!ensure_wifi()){busy=0;cJSON_Delete(body);return;}
    Request *r=calloc(1,sizeof(*r));if(!r){busy=0;cJSON_Delete(body);status_text("Not enough memory.");return;}
    r->kind=kind;r->streaming=kind==SEND||kind==RESUME;
    snprintf(r->server,sizeof(r->server),"%s",server);snprintf(r->token,sizeof(r->token),"%s",token);
    snprintf(r->path,sizeof(r->path),"%s",path);snprintf(r->method,sizeof(r->method),"%s",method);
    if(body){r->body=cJSON_PrintUnformatted(body);cJSON_Delete(body);if(!r->body){busy=0;request_free(r);status_text("Not enough memory.");return;}}
    busy=1;busy_kind=kind;pthread_t thread;
    if(pthread_create(&thread,NULL,worker,r)){busy=0;request_free(r);status_text("Cannot start network worker.");return;}
    pthread_detach(thread);dirty=1;
}
static void open_chat(const char *id) {
    if(busy)return;
    if(strcmp(chat_id,id)){snprintf(chat_id,sizeof(chat_id),"%s",id);draft[0]=0;editing_turn=-1;edit_key[0]=0;reset_view();cJSON_Delete(chat);chat=NULL;rebuild();}
    char p[2048];path_for(p,sizeof(p),"");start_request(OPEN,"GET",p,NULL);
}
static void connect_server(void) {
    if(busy||!server[0])return;
    /* Native firmware owns Wi-Fi setup; never disable its certificate checks. */
    status_text("Connecting...");start_request(CONFIGURE,"GET","/api/config",NULL);
}
static void keyboard_done(char *value) { (void)value;modal=0;dirty=1; }
static void token_done(char *value) {
    modal=0;if(!value){dirty=1;return;}
    snprintf(server,sizeof(server),"%s",server_edit);snprintf(token,sizeof(token),"%s",token_edit);
    connected=0;chat_id[0]=0;last_chat[0]=0;reset_view();cJSON_Delete(chat);chat=NULL;
    cJSON_Delete(history);history=NULL;save_settings();rebuild();connect_server();
}
static void server_done(char *value) {
    modal=0;if(!value){dirty=1;return;}
    char normalized[512];if(!normalize_server(server_edit,normalized,sizeof(normalized))){status_text("Use http://host:port or https://host, without a path, credentials or query.");return;}
    snprintf(server_edit,sizeof(server_edit),"%s",normalized);snprintf(token_edit,sizeof(token_edit),"%s",token);
    modal=1;OpenKeyboard("Access token (blank if disabled)",token_edit,sizeof(token_edit)-1,KBD_NORMAL|KBD_PASSWORD,token_done);
}
static void connection_settings(void) {
    if(busy){status_text("Please wait for the network request to finish.");return;}
    snprintf(server_edit,sizeof(server_edit),"%s",server);modal=1;
    OpenKeyboard("PC server: http://192.168.1.10:8080",server_edit,sizeof(server_edit)-1,KBD_URL,server_done);
}
static void write_prompt(void) {
    if(!connected||!chat_id[0]){status_text("Connect and open or create a chat first.");return;}
    if(is_generating()&&!stream.terminal){status_text("This chat is generating. Wait or use Stop.");return;}
    modal=1;OpenKeyboard("Message (Send submits it)",draft,sizeof(draft)-1,KBD_NORMAL,keyboard_done);
}
static cJSON *request_payload(int retry) {
    cJSON *o=object();
    int request_router=router_disabled;
    if(retry){
        int index=editing_turn>=0?editing_turn:retry_index;
        const cJSON *saved=cJSON_GetArrayItem(cJSON_GetObjectItemCaseSensitive(chat,"turns"),index);
        cJSON_AddNumberToObject(o,"retry_turn",index);
        string(o,"retry_key",editing_turn>=0?edit_key:retry_key);
        if(!router_override)request_router=json_bool(saved,"router_disabled");
        if(editing_turn>=0)string(o,"edited_message",draft);
    }else{string(o,"message",draft);boolean(o,"coding_mode",coding);}
    boolean(o,"router_disabled",request_router);
    string(o,"model",model);string(o,"device",gpu?"gpu":"cpu");
    if(thinking_mode)boolean(o,"think",thinking_mode==1);
    cJSON_AddNumberToObject(o,"context_tokens",context_tokens);
    cJSON_AddItemToObject(o,"generation_settings",settings_json(&parameters));
    return o;
}
static void request_send(int retry) {
    if(busy||!chat_id[0]||(!retry&&!draft[0])||is_generating())return;
    if(retry&&editing_turn<0&&(retry_index<0||strlen(retry_key)!=64)){status_text("Reload and select a saved attempt first.");return;}
    cJSON *o=request_payload(retry);send_consumes_draft=!retry||editing_turn>=0;
    const char *instruction=json_string(o,"message");
    if(retry){const cJSON *ref=cJSON_GetObjectItemCaseSensitive(o,"retry_turn");const cJSON *saved=cJSON_GetArrayItem(cJSON_GetObjectItemCaseSensitive(chat,"turns"),ref?ref->valueint:-1);instruction=editing_turn>=0?draft:json_string(saved,"instruction");}
    reset_view();live_prompt=strdup(instruction);status_text("Sending once; reconnect if the connection is interrupted...");
    char p[2048];path_for(p,sizeof(p),"/messages");start_request(SEND,"POST",p,o);
}
static int last_turn(void) {return cJSON_GetArraySize(cJSON_GetObjectItemCaseSensitive(chat,"turns"))-1;}
static cJSON *new_chat_payload(const char *name){
    cJSON *o=object();if(name&&*name)string(o,"id",name);
    string(o,"model",model);string(o,"thinking",thinking_mode==1?"on":thinking_mode==2?"off":"auto");
    cJSON_AddItemToObject(o,"generation_settings",settings_json(&parameters));return o;
}
static void new_chat_done(char *value){
    modal=0;dirty=1;if(!value)return;
    start_request(CREATE,"POST","/api/chats",new_chat_payload(new_chat_name));status_text("Creating chat...");
}
static void create_chat(void) {
    if(!connected||busy)return;
    if(draft[0]){status_text("Send or clear the current draft before creating another chat.");return;}
    new_chat_name[0]=0;modal=1;OpenKeyboard("Chat name (blank = automatic)",new_chat_name,sizeof(new_chat_name)-1,KBD_NORMAL,new_chat_done);
}
static void rebuild(void) {
    if(selection_active){dirty=1;return;} /* Keep touch offsets stable during streaming. */
    free(text);text=NULL;Buffer b={0};
    char *saved=chat_transcript(chat,1);
    if(saved){buffer_append(&b,saved,strlen(saved),PB_RESPONSE_LIMIT);free(saved);}
    if(generation[0]){
        buffer_append(&b,"\n\nLIVE REQUEST\n",15,PB_RESPONSE_LIMIT);
        const cJSON *g=cJSON_GetObjectItemCaseSensitive(chat,"generation");
        const char *prompt=json_string(g,"text");if(!*prompt&&live_prompt)prompt=live_prompt;if(*prompt)buffer_append(&b,prompt,strlen(prompt),PB_RESPONSE_LIMIT);
        if(stream.thinking){buffer_append(&b,"THINKING\n",9,PB_RESPONSE_LIMIT);buffer_append(&b,stream.thinking,strlen(stream.thinking),PB_RESPONSE_LIMIT);}
        if(stream.answer){buffer_append(&b,"\nANSWER\n",8,PB_RESPONSE_LIMIT);buffer_append(&b,stream.answer,strlen(stream.answer),PB_RESPONSE_LIMIT);}
        if(stream.tools){buffer_append(&b,"\nTOOLS\n",7,PB_RESPONSE_LIMIT);buffer_append(&b,stream.tools,strlen(stream.tools),PB_RESPONSE_LIMIT);}
        if(stream.metrics_received){char metrics[240];snprintf(metrics,sizeof(metrics),"\n[input %d | output %d | %.1fs | %.2f tokens/s]\n",stream.prompt_tokens,stream.generated_tokens,stream.elapsed_seconds,stream.generation_rate);buffer_append(&b,metrics,strlen(metrics),PB_RESPONSE_LIMIT);}
    }
    text=b.data?b.data:strdup("");dirty=1;
}
static void stream_result(Request *r) {
    if(r->generation[0])snprintf(generation,sizeof(generation),"%s",r->generation);
    char *start=r->response.data,*end=start?start+r->response.len:NULL;
    while(start&&start<end){char *newline=memchr(start,'\n',(size_t)(end-start));if(!newline)break;
        cJSON *e=cJSON_ParseWithLength(start,(size_t)(newline-start));
        if(!e){status_text("Invalid stream event; reconnect to the saved chat.");recovery=1;break;}
        int changed=stream_event(&stream,e);cJSON_Delete(e);
        if(changed<0){status_text(stream.status);recovery=2;break;}
        start=newline+1;
    }
    if(stream.context_tokens>0){context_tokens=stream.context_tokens;context_used=stream.context_used;context_estimated=stream.context_estimated;}
    if(stream.status[0]&&!recovery)status_text(stream.status);
    rebuild();
    if(stream.terminal){generation[0]=0;recovery=0;pending_stop=0;open_chat(chat_id);}
    else if(r->transport_error){status_text("Connection interrupted. Reconnecting to the saved run; no resubmission.");next_network=time(NULL)+4;}
    else next_network=time(NULL)+1;
    if(!generation[0]&&!stream.terminal){recovery=1;next_network=time(NULL)+2;}
}
static void complete_request(Request *r) {
    busy=0;
    cJSON *o=NULL;
    if((!r->streaming||r->status<200||r->status>=300)&&r->response.data)o=cJSON_Parse(r->response.data);
    if(r->status<200||r->status>=300||(!r->streaming&&(!o||r->transport_error))){
        char msg[512];const char *e=json_string(o,"error");
        if(r->status==401)snprintf(msg,sizeof(msg),"Access token rejected. Edit Connection settings.");
        else if(*e)snprintf(msg,sizeof(msg),"%s",e);
        else if(r->status>=300&&r->status<400)snprintf(msg,sizeof(msg),"Server redirects are disabled. Set the final server address in Connection.");
        else snprintf(msg,sizeof(msg),"Network/HTTP %ld. Check Wi-Fi and the PC. Tap the round arrow to reconnect.",r->status);
        status_text(msg);
        if(r->kind==SEND&&(r->transport_error||r->status==0||r->status>=500)){recovery=1;next_network=time(NULL)+3;status_text("Send outcome uncertain. Checking saved chat; the request will NOT be resent.");}
        if(r->kind==RESUME){recovery=1;next_network=time(NULL)+4;}
        cJSON_Delete(o);return;
    }
    if(r->kind==CONFIGURE){
        if(!cJSON_IsArray(cJSON_GetObjectItemCaseSensitive(o,"models"))||!cJSON_IsString(cJSON_GetObjectItemCaseSensitive(o,"default_model"))){status_text("This address does not return an Ollama Chat configuration.");cJSON_Delete(o);return;}
        cJSON_Delete(configuration);configuration=o;o=NULL;connected=1;
        if(!model[0])snprintf(model,sizeof(model),"%s",json_string(configuration,"default_model"));
        status_text("Connected. Choose a chat or New.");
        start_request(HISTORY,"GET","/api/chats",NULL);
    } else if(r->kind==HISTORY){
        cJSON_Delete(history);history=o;o=NULL;
        if(last_chat[0]){char id[512];snprintf(id,sizeof(id),"%s",last_chat);last_chat[0]=0;open_chat(id);}
        else open_menu(HISTORY,0);
    } else if(r->kind==CREATE){
        char id[512];snprintf(id,sizeof(id),"%s",json_string(o,"id"));
        chat_id[0]=0;open_chat(id);
    } else if(r->kind==OPEN){
        cJSON_Delete(chat);chat=o;o=NULL;
        snprintf(model,sizeof(model),"%s",json_string(chat,"model"));
        const char *think=json_string(chat,"thinking");thinking_mode=!strcmp(think,"on")?1:!strcmp(think,"off")?2:0;
        coding=json_bool(chat,"coding_mode");if(!router_override)router_disabled=json_bool(chat,"router_disabled");
        settings_restore(&parameters,cJSON_GetObjectItemCaseSensitive(chat,"generation_settings"));
        tool_iterations_explicit=cJSON_IsObject(cJSON_GetObjectItemCaseSensitive(chat,"generation_settings"));
        const cJSON *usage=cJSON_GetObjectItemCaseSensitive(chat,"context_usage");
        const cJSON *used=cJSON_GetObjectItemCaseSensitive(usage,"used_tokens");context_used=cJSON_IsNumber(used)?used->valueint:0;context_estimated=json_bool(usage,"estimated");
        const cJSON *limit=cJSON_GetObjectItemCaseSensitive(chat,"context_tokens");if(cJSON_IsNumber(limit))context_tokens=limit->valueint;
        const cJSON *g=cJSON_GetObjectItemCaseSensitive(chat,"generation");
        if(cJSON_IsObject(g)){
            coding=json_bool(g,"coding_mode");if(!router_override)router_disabled=json_bool(g,"router_disabled");
            if(cJSON_IsObject(cJSON_GetObjectItemCaseSensitive(g,"generation_settings")))settings_restore(&parameters,cJSON_GetObjectItemCaseSensitive(g,"generation_settings"));
            const char *active_think=json_string(g,"thinking");thinking_mode=!strcmp(active_think,"on")?1:!strcmp(active_think,"off")?2:0;
            if(strcmp(generation,json_string(g,"id"))){stream_reset(&stream);snprintf(generation,sizeof(generation),"%s",json_string(g,"id"));}
            recovery=0;status_text("Reattached to the running request.");next_network=time(NULL);
        }else{
            generation[0]=0;stream_reset(&stream);
            if(recovery)status_text("No active run. Inspect the saved attempt before sending again.");else status_text("Ready");
            recovery=0;
        }
        retry_index=last_turn();const cJSON *turn=cJSON_GetArrayItem(cJSON_GetObjectItemCaseSensitive(chat,"turns"),retry_index);
        snprintf(retry_key,sizeof(retry_key),"%s",json_string(turn,"retry_key"));
        save_settings();rebuild();
    } else if(r->kind==REMOVE_CHAT){
        chat_id[0]=0;last_chat[0]=0;draft[0]=0;editing_turn=-1;selected_turn=-1;reset_view();
        cJSON_Delete(chat);chat=NULL;save_settings();rebuild();status_text("Chat deleted.");start_request(HISTORY,"GET","/api/chats",NULL);
    } else if(r->kind==SELECT_BRANCH||r->kind==REMOVE_ATTEMPT){
        selected_turn=-1;editing_turn=-1;open_chat(chat_id);
    } else if(r->kind==MODEL){
        snprintf(model,sizeof(model),"%s",pending_model);status_text("Model changed for this chat.");open_chat(chat_id);
    } else if(r->kind==THINK){open_chat(chat_id);
    } else if(r->kind==STOP){pending_stop=0;status_text("Stop requested; waiting for the saved result.");
    } else if(r->kind==CONTEXT){stream.context_id[0]=0;status_text("Context expansion accepted.");
    } else if(r->streaming){
        if(r->kind==SEND&&r->generation[0]&&send_consumes_draft){draft[0]=0;editing_turn=-1;edit_key[0]=0;}
        stream_result(r);
    }
    cJSON_Delete(o);
}
static void menu_item(int pos,int code,const char *label) {
    snprintf(menu_labels[pos],sizeof(menu_labels[pos]),"%s",label);
    menu[pos]=(imenu){ITEM_ACTIVE,(short)code,menu_labels[pos],NULL};
}
static void settings_done(char *value){
    modal=0;dirty=1;if(!value)return;
    if(!settings_edit(&parameters,setting_field,setting_input)){status_text("Invalid setting. Use the range/format shown in its title.");return;}
    if(setting_field==3)tool_iterations_explicit=1;
    save_settings();status_text("Generation settings updated for the next request.");
}
static void edit_setting(int field){
    if(!idle_settings())return;
    setting_field=field;const char *title="";int flags=KBD_NORMAL;
    if(field==1){snprintf(setting_input,sizeof(setting_input),"%.3g",parameters.temperature);title="Temperature: 0 to 2";}
    if(field==2){snprintf(setting_input,sizeof(setting_input),"%d",parameters.max_output_tokens);title="Output tokens: 1 to 8192";flags=KBD_NUMERIC;}
    if(field==3){snprintf(setting_input,sizeof(setting_input),"%d",parameters.max_tool_iterations);title="Tool iterations: 1 to 12";flags=KBD_NUMERIC;}
    if(field==4){snprintf(setting_input,sizeof(setting_input),"%d",parameters.timeout);title="Inference timeout: 10 to 3600 seconds";flags=KBD_NUMERIC;}
    if(field==5){snprintf(setting_input,sizeof(setting_input),"%s",parameters.keep_alive);title="Keep-alive: 5m, 30s, 1h, 0 or -1";}
    modal=1;OpenKeyboard(title,setting_input,sizeof(setting_input)-1,flags,settings_done);
}
static int select_saved_turn(int index){
    const cJSON *turn=cJSON_GetArrayItem(cJSON_GetObjectItemCaseSensitive(chat,"turns"),index);
    const char *key=json_string(turn,"retry_key");
    if(!turn||strlen(key)!=64){status_text("This attempt changed. Reload the chat.");return 0;}
    selected_turn=retry_index=index;snprintf(retry_key,sizeof(retry_key),"%s",key);return 1;
}
static void begin_edit(void){
    if(!idle_settings()||!select_saved_turn(selected_turn))return;
    if(draft[0]){status_text("Send or clear your current draft before editing another message.");return;}
    const cJSON *turn=cJSON_GetArrayItem(cJSON_GetObjectItemCaseSensitive(chat,"turns"),selected_turn);
    const char *prompt=json_string(turn,"instruction");
    if(strlen(prompt)>=sizeof(draft)){status_text("This prompt is too large for the native keyboard.");return;}
    snprintf(draft,sizeof(draft),"%s",prompt);editing_turn=selected_turn;snprintf(edit_key,sizeof(edit_key),"%s",retry_key);
    status_text("Editing saved prompt. Send creates a new attempt and retains its images.");
    modal=1;OpenKeyboard("Edit saved prompt; Send creates a new attempt",draft,sizeof(draft)-1,KBD_NORMAL,keyboard_done);
}
static void attempt_mutation(int kind){
    if(!idle_settings()||!select_saved_turn(selected_turn))return;
    cJSON *o=object();string(o,"retry_key",retry_key);char p[2048];
    if(kind==SELECT_BRANCH){cJSON_AddNumberToObject(o,"turn_index",selected_turn);path_for(p,sizeof(p),"/branch");start_request(kind,"PATCH",p,o);}
    else{char suffix[80];snprintf(suffix,sizeof(suffix),"/attempts/%d",selected_turn);path_for(p,sizeof(p),suffix);start_request(kind,"DELETE",p,o);}
}
static void selection_clear(void){selection_active=selection_dragging=0;rebuild();}
static void paste_into_write(const char *value){
    if(!value||!*value){status_text("Nothing copied yet.");return;}
    if(!connected||!chat_id[0]||is_generating()){status_text("Open an idle chat before putting text in Write.");return;}
    size_t n=strlen(draft),add=strlen(value);
    if(n+add+(n?1:0)>=sizeof(draft)){status_text("Selected text plus draft exceeds the 20,000-byte Write limit. Select less text.");return;}
    if(n)draft[n++]='\n';
    memcpy(draft+n,value,add+1);selection_clear();write_prompt();
}
static char *selection_copy(void){
    size_t lo=selection_anchor<selection_end?selection_anchor:selection_end;
    size_t hi=selection_anchor>selection_end?selection_anchor:selection_end;
    if(!selection_active||!text||hi<=lo)return NULL;
    if(hi-lo>20000){status_text("Selection exceeds 20,000 bytes. Select a smaller part.");return NULL;}
    char *value=malloc(hi-lo+1);if(value){memcpy(value,text+lo,hi-lo);value[hi-lo]=0;}return value;
}
static void choose_menu(int index) {
    modal=0;dirty=1;
    if(index<=0)return;
    if(index==900){open_menu(menu_mode,menu_offset+MENU_PAGE);return;}
    if(index==901){open_menu(menu_mode,menu_offset-MENU_PAGE);return;}
    if(menu_mode==TEXT_ACTIONS){
        if(index==3){selection_clear();return;}
        char *value=selection_copy();if(!value)return;
        if(index==1){free(copied_text);copied_text=value;selection_clear();status_text("Copied. Options > Paste copied text into Write.");}
        else{paste_into_write(value);free(value);}
    }else if(menu_mode==PARAMETERS){
        if(index>=1&&index<=5)edit_setting(index);
        else if(index==6&&idle_settings()){settings_default(&parameters);tool_iterations_explicit=0;save_settings();status_text("Generation defaults restored.");}
    }else if(menu_mode==ATTEMPTS){
        int total=cJSON_GetArraySize(cJSON_GetObjectItemCaseSensitive(chat,"turns"));
        if(select_saved_turn(total-menu_offset-index))open_menu(ATTEMPT_ACTIONS,0);
    }else if(menu_mode==ATTEMPT_ACTIONS){
        if(!idle_settings()||!select_saved_turn(selected_turn))return;
        if(index==1){if(editing_turn>=0){status_text("Send or clear the edited draft first.");return;}request_send(1);}
        else if(index==2)begin_edit();
        else if(index==3)attempt_mutation(SELECT_BRANCH);
        else if(index==4)open_menu(CONFIRM_DELETE_ATTEMPT,0);
    }else if(menu_mode==CONFIRM_DELETE_CHAT){
        if(index==1&&idle_settings()){char p[2048];path_for(p,sizeof(p),"");start_request(REMOVE_CHAT,"DELETE",p,NULL);}
    }else if(menu_mode==CONFIRM_DELETE_ATTEMPT){
        if(index==1)attempt_mutation(REMOVE_ATTEMPT);
    }else if(menu_mode==HISTORY){
        const cJSON *item=cJSON_GetArrayItem(cJSON_GetObjectItemCaseSensitive(history,"chats"),menu_offset+index-1);
        if(item)open_chat(json_string(item,"id"));
    }else if(menu_mode==MODEL){
        const cJSON *item=cJSON_GetArrayItem(cJSON_GetObjectItemCaseSensitive(configuration,"models"),menu_offset+index-1);
        if(cJSON_IsString(item)&&!generation[0]){
            if(!chat_id[0]){snprintf(model,sizeof(model),"%s",item->valuestring);return;}
            snprintf(pending_model,sizeof(pending_model),"%s",item->valuestring);
            cJSON *o=object();string(o,"model",pending_model);char p[2048];path_for(p,sizeof(p),"/model");start_request(MODEL,"PATCH",p,o);
        }
    }else if(menu_mode==THINK){
        if(is_generating()){status_text("Change Thinking after the current request ends.");return;}
        thinking_mode=index-1;
        if(chat_id[0]){cJSON *o=object();string(o,"thinking",thinking_mode==1?"on":thinking_mode==2?"off":"auto");char p[2048];path_for(p,sizeof(p),"/thinking");start_request(THINK,"PATCH",p,o);}
    }else{
        if(index==1){gpu=!gpu;status_text(gpu?"Next request will use GPU on the PC.":"Next request will use CPU on the PC.");}
        if(index==2){if(!idle_settings())return;if(!coding&&!json_bool(configuration,"coding_workspace")){status_text("The connected server does not advertise coding workspace support.");return;}coding=!coding;if(coding&&!tool_iterations_explicit&&parameters.max_tool_iterations==4)parameters.max_tool_iterations=12;status_text(coding?"Coding workspace enabled for the next message.":"Normal tools enabled for the next message.");}
        if(index==3)open_menu(THINK,0);
        if(index==4){if(idle_settings()){if(select_saved_turn(last_turn()))open_menu(ATTEMPT_ACTIONS,0);}}
        if(index==5){follow=1;page=page_count-1;dirty=1;}
        if(index==7){draft[0]=0;editing_turn=-1;edit_key[0]=0;status_text("Draft cleared; editing cancelled.");}
        if(index==9||index==10){
            if(stream.context_id[0]){cJSON *o=object();string(o,"request_id",stream.context_id);cJSON_AddNumberToObject(o,"factor",index==9?1.5:2);char p[2048];path_for(p,sizeof(p),"/context");start_request(CONTEXT,"POST",p,o);}
            else status_text("No context expansion decision is pending.");
        }
        if(index==11)CloseApp();
        if(index==12&&idle_settings()){router_disabled=!router_disabled;router_override=1;save_settings();status_text(router_disabled?"Router disabled. This preference stays saved until you change it. Tools remain available.":"Router enabled. This preference stays saved until you change it.");}
        if(index==17)pending_ui=100;
        if(index==14&&idle_settings())open_menu(ATTEMPTS,0);
        if(index==16)paste_into_write(copied_text);
        if(index==15&&chat_id[0]&&idle_settings())open_menu(CONFIRM_DELETE_CHAT,0);
    }
}
static void open_menu(int mode,int offset) {
    if(busy&&mode!=TEXT_ACTIONS){status_text("Network request in progress; try again in a few seconds.");return;}
    memset(menu,0,sizeof(menu));menu_mode=mode;menu_offset=offset<0?0:offset;int count=0;
    if(mode==TEXT_ACTIONS){
        menu_item(count++,1,"Copy selected text (app clipboard)");
        menu_item(count++,2,"Put selected text in Write...");menu_item(count++,3,"Clear selection");
    }else if(mode==PARAMETERS){
        char label[160];snprintf(label,sizeof(label),"Temperature: %.3g",parameters.temperature);menu_item(count++,1,label);
        snprintf(label,sizeof(label),"Maximum output tokens: %d",parameters.max_output_tokens);menu_item(count++,2,label);
        snprintf(label,sizeof(label),"Tool iterations: %d",parameters.max_tool_iterations);menu_item(count++,3,label);
        snprintf(label,sizeof(label),"Timeout: %d seconds",parameters.timeout);menu_item(count++,4,label);
        snprintf(label,sizeof(label),"Model keep-alive: %s",parameters.keep_alive);menu_item(count++,5,label);
        menu_item(count++,6,"Restore generation defaults");
    }else if(mode==ATTEMPTS){
        const cJSON *array=cJSON_GetObjectItemCaseSensitive(chat,"turns");menu_total=cJSON_GetArraySize(array);
        for(int i=menu_offset;i<menu_total&&i<menu_offset+MENU_PAGE;i++){
            int index=menu_total-i-1;const cJSON *turn=cJSON_GetArrayItem(array,index);char label[256];
            snprintf(label,sizeof(label),"%d %s%s%.160s",index+1,json_bool(turn,"success")?"":"[Incomplete] ",json_bool(turn,"active_branch")?"":"[Alternative] ",json_string(turn,"instruction"));
            menu_item(count++,i-menu_offset+1,label);
        }
        if(menu_offset+MENU_PAGE<menu_total)menu_item(count++,900,"Next list page");
        if(menu_offset>0)menu_item(count++,901,"Previous list page");
        if(!count){status_text("This chat has no saved attempts.");return;}
    }else if(mode==ATTEMPT_ACTIONS){
        menu_item(count++,1,"Retry this attempt");menu_item(count++,2,"Edit prompt as a new attempt...");
        menu_item(count++,3,"Use this attempt as the context branch");menu_item(count++,4,"Delete this alternative attempt...");
    }else if(mode==CONFIRM_DELETE_CHAT||mode==CONFIRM_DELETE_ATTEMPT){
        menu_item(count++,2,"Cancel - keep it");
        menu_item(count++,1,mode==CONFIRM_DELETE_CHAT?"Confirm: delete this chat and all its turns":"Confirm: delete the selected alternative attempt");
    }else if(mode==HISTORY||mode==MODEL){
        const cJSON *array=cJSON_GetObjectItemCaseSensitive(mode==HISTORY?history:configuration,mode==HISTORY?"chats":"models");
        menu_total=cJSON_GetArraySize(array);
        for(int i=menu_offset;i<menu_total&&i<menu_offset+MENU_PAGE;i++){
            const cJSON *v=cJSON_GetArrayItem(array,i);char label[256];
            if(mode==HISTORY)snprintf(label,sizeof(label),"%s%s",json_bool(v,"generating")?"[Running] ":"",*json_string(v,"title")?json_string(v,"title"):json_string(v,"id"));
            else snprintf(label,sizeof(label),"%s",cJSON_IsString(v)?v->valuestring:"");
            menu_item(count++,i-menu_offset+1,label);
        }
        if(menu_offset+MENU_PAGE<menu_total)menu_item(count++,900,"Next list page");
        if(menu_offset>0)menu_item(count++,901,"Previous list page");
        if(!count){status_text(mode==HISTORY?"No chats yet. Tap New.":"No installed models were returned.");return;}
    }else if(mode==THINK){menu_item(count++,1,"Thinking: Auto");menu_item(count++,2,"Thinking: On");menu_item(count++,3,"Thinking: Off");
    }else{
        char label[160];snprintf(label,sizeof(label),"Run on: %s (tap to switch)",gpu?"GPU":"CPU");menu_item(count++,1,label);
        snprintf(label,sizeof(label),"Coding workspace: %s",coding?"On":"Off");menu_item(count++,2,label);
        snprintf(label,sizeof(label),"Tool router: %s (tap to switch)",router_disabled?"DISABLED":"enabled");menu_item(count++,12,label);
        menu_item(count++,3,"Thinking setting...");menu_item(count++,17,"Connection...");menu_item(count++,4,"Latest attempt actions...");menu_item(count++,14,"All saved attempts...");
        menu_item(count++,5,"Go to latest output");
        menu_item(count++,7,"Clear unsent draft");
        if(stream.context_id[0]){menu_item(count++,9,"Expand context 1.5x (RAM checked)");menu_item(count++,10,"Expand context 2x (RAM checked)");}
        if(chat_id[0])menu_item(count++,15,"Delete current chat...");
        menu_item(count++,16,"Paste copied text into Write...");
        menu_item(count++,11,"Exit (leave server work running)");
    }
    if(mode!=HISTORY&&mode!=MODEL&&mode!=ATTEMPTS&&count>MENU_PAGE){
        int total=count,shown=total-menu_offset;if(shown>MENU_PAGE)shown=MENU_PAGE;if(shown<0)shown=0;
        char labels[MENU_PAGE][256];int codes[MENU_PAGE];
        for(int i=0;i<shown;i++){codes[i]=menu[menu_offset+i].index;snprintf(labels[i],sizeof(labels[i]),"%s",menu[menu_offset+i].text);}
        memset(menu,0,sizeof(menu));count=0;
        for(int i=0;i<shown;i++)menu_item(count++,codes[i],labels[i]);
        if(menu_offset+MENU_PAGE<total)menu_item(count++,900,"Next list page");
        if(menu_offset>0)menu_item(count++,901,"Previous list page");
    }
    menu_count=count;modal=2;dirty=1;render(1);
}
static size_t next_line(size_t pos) {
    size_t start=pos,last_space=0;int width=screen_w-40;
    while(text[pos]&&text[pos]!='\n'){
        unsigned char c=(unsigned char)text[pos];size_t n=c<0x80?1:c<0xe0?2:c<0xf0?3:4;
        for(size_t k=1;k<n;k++)if(!text[pos+k]){n=k;break;}
        if(text[pos]==' '||text[pos]=='\t')last_space=pos+1;
        /* StringWidth measures an actual UTF-8 string, without assuming the
           SDK's StringWidthExt length unit matches byte offsets. */
        char saved=text[pos+n];text[pos+n]=0;
        int measured=StringWidth(text+start);text[pos+n]=saved;
        if(measured>width){
            if(last_space>start)return last_space;
            return pos>start?pos:pos+n;
        }
        pos+=n;
    }
    return text[pos]=='\n'?pos+1:pos;
}
static void paginate(void) {
    page_count=1;page_starts[0]=0;if(!text)return;
    int lines=body_h/(font->height+6);if(lines<1)lines=1;int used=0;size_t p=0;
    SetFont(font,BLACK);
    while(text[p]){
        size_t next=next_line(p);if(next<=p)break;p=next;used++;
        if(used>=lines&&text[p]){if(page_count>=MAX_PAGES)break;page_starts[page_count++]=p;used=0;}
    }
    if(follow)page=page_count-1;
    if(page>=page_count)page=page_count-1;
    if(page<0)page=0;
}
/* Respect the firmware's current canvas and clipping window. ScreenWidth and
   ScreenHeight alone may include space reserved outside this application's view. */
static void viewport(void) {
    int x,y,w,h;GetClip(&x,&y,&w,&h);
    icanvas *canvas=GetCanvas();
    int width=ScreenWidth(),height=ScreenHeight();
    if(canvas){if(canvas->width>0&&canvas->width<width)width=canvas->width;
               if(canvas->height>0&&canvas->height<height)height=canvas->height;}
    origin_x=x>0?x:0;origin_y=y>0?y:0;
    int right=x+w,bottom=y+h;
    if(w<=0||right>width)right=width;
    if(h<=0||bottom>height)bottom=height;
    if(origin_x>=right||origin_y>=bottom){origin_x=origin_y=0;right=width;bottom=height;}
    screen_w=right-origin_x;screen_h=bottom-origin_y;
    row_height=screen_h/8;if(row_height>76)row_height=76;if(row_height<36)row_height=36;
    body_y=ROW*3+12;body_h=screen_h-body_y-ROW*2-12;
    if(body_h<1)body_h=1;
}
static void text_box(int x,int y,int w,int h,const char *s,int flags) {
    int cx,cy,cw,ch;GetClip(&cx,&cy,&cw,&ch);
    x+=origin_x;y+=origin_y;
    int left=x>cx?x:cx,top=y>cy?y:cy;
    int right=x+w<cx+cw?x+w:cx+cw,bottom=y+h<cy+ch?y+h:cy+ch;
    if(w>0&&h>0&&right>left&&bottom>top){
        SetClip(left,top,right-left,bottom-top);
        DrawTextRect(x,y,w,h,s,flags);
    }
    SetClip(cx,cy,cw,ch);
}
static void button_at(int col,int columns,int y,const char *label) {
    int x=col*screen_w/columns,w=(col+1)*screen_w/columns-x;
    DrawRect(origin_x+x+3,origin_y+y+3,w-6,ROW-6,BLACK);
    SetFont(small,BLACK);text_box(x+8,y+8,w-16,ROW-16,label,ALIGN_CENTER|VALIGN_MIDDLE);
}
static void render(int full) {
    if(hidden||modal==1||!display_ready)return;
    int cx,cy,cw,ch;GetClip(&cx,&cy,&cw,&ch);
    viewport();
    icanvas *canvas=GetCanvas();
    int geometry[]={origin_x,origin_y,screen_w,screen_h,ScreenWidth(),ScreenHeight(),
        canvas?canvas->width:0,canvas?canvas->height:0,canvas?canvas->scanline:0,
        canvas?canvas->depth:0,GetOrientation(),font->height,small->height};
    static int old_geometry[13];
    if(memcmp(old_geometry,geometry,sizeof(geometry))){display_log("geometry");memcpy(old_geometry,geometry,sizeof(geometry));full=1;}
    SetClip(origin_x,origin_y,screen_w,screen_h);
    paginate();FillArea(origin_x,origin_y,screen_w,screen_h,WHITE);
    SetFont(small,BLACK);char title[512];snprintf(title,sizeof(title),"%s",chat?json_string(chat,"title"):"Ollama Chat - PocketBook 1.8");
    text_box(16,8,screen_w-ROW-24,ROW-12,title,ALIGN_LEFT|VALIGN_MIDDLE);
    DrawRect(origin_x+screen_w-ROW+3,origin_y+3,ROW-6,ROW-6,BLACK);
    text_box(screen_w-ROW+8,8,ROW-16,ROW-16,"↻",ALIGN_CENTER|VALIGN_MIDDLE);
    button_at(0,3,ROW,"Chats");button_at(1,3,ROW,"New");button_at(2,3,ROW,"Generation settings");
    button_at(0,2,ROW*2,model[0]?model:"Model");button_at(1,2,ROW*2,"Options");
    SetFont(font,BLACK);
    size_t p=page_starts[page];int y=body_y,lines=body_h/(font->height+6);
    for(int i=0;text&&text[p]&&i<lines;i++){
        size_t end=next_line(p),n=end-p;if(n&&text[p+n-1]=='\n')n--;
        char *line=malloc(n+1);if(!line)break;memcpy(line,text+p,n);line[n]=0;
        size_t lo=selection_anchor<selection_end?selection_anchor:selection_end;
        size_t hi=selection_anchor>selection_end?selection_anchor:selection_end;
        if(selection_active&&lo<p+n&&hi>p){
            size_t a=lo>p?lo-p:0,b=hi<p+n?hi-p:n;
            char saved=line[a];line[a]=0;int left=StringWidth(line);line[a]=saved;
            saved=line[b];line[b]=0;int right=StringWidth(line);line[b]=saved;
            if(right>left)FillArea(origin_x+20+left,origin_y+y,right-left,font->height+6,LGRAY);
        }
        text_box(20,y,screen_w-40,font->height+6,line,ALIGN_LEFT|VALIGN_TOP);free(line);
        p=end;y+=font->height+6;
    }
    int bottom=screen_h-ROW*2;
    button_at(0,4,bottom,"Previous");char label[96];snprintf(label,sizeof(label),"%d / %d",page+1,page_count);button_at(1,4,bottom,label);
    button_at(2,4,bottom,"Write");button_at(3,4,bottom,is_generating()||pending_stop?"STOP":"Send");
    SetFont(small,BLACK);char footer[800];
    snprintf(footer,sizeof(footer),"v1.8 | %s%s | %s | %s | router %s | ctx %s%d/%d%s%s",notice,busy?" [network]":"",gpu?"GPU":"CPU",thinking_mode==1?"Think On":thinking_mode==2?"Think Off":"Think Auto",router_disabled?"Off":"On",context_estimated?"~":"",context_used,context_tokens,draft[0]?" | draft ready":"",editing_turn>=0?" | editing attempt":"");
    text_box(16,screen_h-ROW+5,screen_w-32,ROW-10,footer,ALIGN_LEFT|VALIGN_TOP);
    if(modal==2){
        menu_w=screen_w-48;menu_x=24;
        menu_row=screen_h/(menu_count+3);if(menu_row>76)menu_row=76;
        menu_h=menu_count*menu_row;menu_y=(screen_h-menu_h)/2;
        FillArea(origin_x+menu_x,origin_y+menu_y,menu_w,menu_h,WHITE);
        DrawRect(origin_x+menu_x,origin_y+menu_y,menu_w,menu_h,BLACK);
        SetFont(small,BLACK);
        for(int i=0;i<menu_count;i++){
            if(i)DrawRect(origin_x+menu_x,origin_y+menu_y+i*menu_row,menu_w,1,BLACK);
            text_box(menu_x+12,menu_y+i*menu_row+4,menu_w-24,menu_row-8,menu[i].text,ALIGN_LEFT|VALIGN_MIDDLE);
        }
    }
    if(full||++refresh_count>=12){FullUpdate();refresh_count=0;}else PartialUpdate(origin_x,origin_y,screen_w,screen_h);
    SetClip(cx,cy,cw,ch);
    dirty=0;full_repaint=0;last_draw=time(NULL);
}
static void tick(void) {
    if(hidden||!display_ready)return;
    if(modal==2&&dirty)render(1);
    if(!modal){
        /* Finish a paint callback before opening Wi-Fi or doing other startup
           work; the firmware must be allowed to finish its show sequence. */
        if(full_repaint){render(1);SetHardTimer("ollama-chat",tick,250);return;}
        if(startup_connect){startup_connect=0;connect_server();SetHardTimer("ollama-chat",tick,250);return;}
        pthread_mutex_lock(&result_lock);Request *r=result;result=NULL;pthread_mutex_unlock(&result_lock);
        if(r){complete_request(r);request_free(r);}
        if(!busy){
            if(pending_stop){char p[2048];path_for(p,sizeof(p),"/cancel");pending_stop=0;start_request(STOP,"POST",p,object());}
            else if(pending_ui){
                int action=pending_ui;pending_ui=0;
                if(action==HISTORY)start_request(HISTORY,"GET","/api/chats",NULL);
                else if(action==CREATE)create_chat();
                else if(action==100)connection_settings();
                else if(action==102){if(connected&&chat_id[0])open_chat(chat_id);else connect_server();}
                else open_menu(action==101?0:action==PARAMETERS?PARAMETERS:MODEL,0);
            }
            else if(connected&&recovery==1&&time(NULL)>=next_network){next_network=time(NULL)+5;open_chat(chat_id);}
            else if(connected&&generation[0]&&!stream.terminal&&!recovery&&time(NULL)>=next_network){
                char p[2048],suffix[256];snprintf(suffix,sizeof(suffix),"/generation/%s?after=%ld",generation,stream.cursor);path_for(p,sizeof(p),suffix);start_request(RESUME,"GET",p,NULL);
            }
        }
        if(dirty&&time(NULL)-last_draw>=2)render(0);
    }
    SetHardTimer("ollama-chat",tick,250);
}
static void page_move(int delta) {if(selection_active)selection_clear();follow=0;page+=delta;if(page<0)page=0;if(page>=page_count)page=page_count-1;dirty=1;render(0);}
/* Map visible text coordinates to UTF-8 boundaries using the same wrapping
   and font measurements as the renderer. */
static size_t text_position(int x,int y){
    size_t p=page_starts[page];int row=(y-body_y)/(font->height+6);
    SetFont(font,BLACK);
    for(int i=0;i<row&&text[p];i++)p=next_line(p);
    size_t end=next_line(p);if(end>p&&text[end-1]=='\n')end--;
    size_t start=p;
    while(p<end){size_t n=p+1;while(n<end&&((unsigned char)text[n]&0xc0)==0x80)n++;
        char saved=text[n];text[n]=0;int w=StringWidth(text+start);text[n]=saved;
        if(x-20<w)return p;
        p=n;
    }
    return end;
}
static void selection_touch(int type,int x,int y){
    size_t pos=text_position(x,y);
    if(type==EVT_POINTERLONG){selection_active=selection_dragging=1;follow=0;selection_anchor=pos;selection_end=pos;
        if(text[pos]){selection_end++;while(((unsigned char)text[selection_end]&0xc0)==0x80)selection_end++;}}
    else selection_end=pos;
    dirty=1;render(0);
    if(type==EVT_POINTERUP){selection_dragging=0;if(selection_end!=selection_anchor)open_menu(TEXT_ACTIONS,0);else selection_clear();}
}
static int handler(int type,int a,int b) {
    if(type==EVT_INIT){
        font=OpenFont("LiberationSans",34,1);small=OpenFont("LiberationSans",27,1);
        if(!font||!small){CloseApp();return 0;}
        /* INIT is for setup only. InkView may replace/resize the drawing
           surface after it returns, so the first paint must wait for SHOW. */
        SetPanelType(0);int orientation=GetGlobalOrientation();
        if(orientation<0||orientation>3)orientation=GetOrientation();
        SetOrientation(orientation>=0&&orientation<=3?orientation:0);
        settings_default(&parameters);load_settings();rebuild();startup_connect=server[0]!=0;display_log("init");
    }else if(type==EVT_SHOW||type==EVT_FOREGROUND||type==EVT_ORIENTATION){
        if(type==EVT_ORIENTATION){SetOrientation(a);display_log("orientation");}
        else display_log(type==EVT_SHOW?"show":"foreground");
        hidden=0;display_ready=1;full_repaint=dirty=1;SetHardTimer("ollama-chat",tick,100);
    }else if(type==EVT_HIDE||type==EVT_BACKGROUND){display_log("background");hidden=1;ClearTimer(tick);
    }else if(type==EVT_EXIT){ClearTimer(tick); /* Exiting only detaches; no cancellation API is sent. */
    }else if(type==EVT_POINTERCANCEL&&selection_active&&!modal){selection_clear();render(0);
    }else if(!modal&&text&&(type==EVT_POINTERLONG||
              (selection_active&&(selection_dragging||(b-origin_y>=body_y&&b-origin_y<body_y+body_h))&&
               (type==EVT_POINTERMOVE||type==EVT_POINTERDRAG||type==EVT_POINTERUP)))){
        int x=a-origin_x,y=b-origin_y;
        if(x>=20&&x<screen_w-20&&y>=body_y&&y<body_y+body_h)selection_touch(type,x,y);
        else if(type==EVT_POINTERUP&&selection_active){selection_dragging=0;open_menu(TEXT_ACTIONS,0);}
    }else if(modal==2&&(type==EVT_POINTERUP||type==EVT_KEYRELEASE)){
        if(type==EVT_POINTERUP){
            a-=origin_x;b-=origin_y;
            int index=0;
            if(a>=menu_x&&a<menu_x+menu_w&&b>=menu_y&&b<menu_y+menu_h)
                index=menu[(b-menu_y)/menu_row].index;
            choose_menu(index); /* Consume outside taps; never forward to the chat. */
        }else if(a==IV_KEY_BACK||a==IV_KEY_HOME||a==IV_KEY_LEFT||a==IV_KEY_PREV||a==IV_KEY_PREV2||a==IV_KEY_MENU)choose_menu(0);
        if(!modal)render(1);
    }else if(type==EVT_KEYRELEASE){
        if(a==IV_KEY_PREV||a==IV_KEY_PREV2||a==IV_KEY_LEFT)page_move(-1);
        else if(a==IV_KEY_NEXT||a==IV_KEY_NEXT2||a==IV_KEY_RIGHT)page_move(1);
        else if(a==IV_KEY_BACK||a==IV_KEY_HOME)CloseApp();
        else if(a==IV_KEY_MENU)pending_ui=101;
    }else if(type==EVT_POINTERUP&&!modal){
        if(selection_active)selection_clear();
        a-=origin_x;b-=origin_y;
        if(a<0||a>=screen_w||b<0||b>=screen_h)return 0;
        if(b>=0&&b<ROW&&a>=screen_w-ROW){wifi_retry_after=0;pending_ui=102;status_text("Reconnecting...");}
        else if(b>=ROW&&b<ROW*2){int col=a*3/screen_w;
            if(col==0){if(connected){pending_ui=HISTORY;status_text("Opening chat list...");}}
            else if(col==1){pending_ui=CREATE;status_text("Creating a new chat...");}
            else{pending_ui=PARAMETERS;status_text("Opening generation settings...");}
        }else if(b>=ROW*2&&b<ROW*3){int col=a*2/screen_w;
            if(col==0){if(!is_generating())pending_ui=MODEL;else status_text("Change model when this request finishes.");}
            else if(col==1)pending_ui=101;
        }else if(b>=screen_h-ROW*2&&b<screen_h-ROW){int col=a*4/screen_w;
            if(col==0)page_move(-1);else if(col==1)page_move(1);else if(col==2)write_prompt();
            else if(is_generating()){pending_stop=1;status_text("Stop queued; waiting for the current network request.");}else request_send(editing_turn>=0);
        }
    }
    return 0;
}
int main(void) {curl_global_init(CURL_GLOBAL_DEFAULT);InkViewMain(handler);return 0;}
