/* API-contract/state checks against the actual native client. No inference or
   generation is started. CONFIG is overridden to a temporary directory. */
#define main pocketbook_application_main
#include "../src/app.c"
#undef main
#include <assert.h>
static int number(const cJSON *o,const char *name){const cJSON *v=cJSON_GetObjectItemCaseSensitive(o,name);assert(cJSON_IsNumber(v));return v->valueint;}
static cJSON *turn(const char *instruction,char key,int disabled,int code){
    cJSON *t=object();string(t,"instruction",instruction);char k[65];memset(k,key,64);k[64]=0;string(t,"retry_key",k);
    boolean(t,"router_disabled",disabled);boolean(t,"coding_mode",code);boolean(t,"active_branch",1);
    cJSON *images=cJSON_CreateArray();cJSON_AddItemToArray(images,object());cJSON_AddItemToObject(t,"attachments",images);return t;
}
int main(void){
    settings_default(&parameters);assert(parameters.max_tool_iterations==4&&parameters.max_output_tokens==2048);
    assert(!settings_edit(&parameters,1,"nan")&&!settings_edit(&parameters,1,"inf")&&!settings_edit(&parameters,1,"2.1"));
    assert(!settings_edit(&parameters,2,"0")&&!settings_edit(&parameters,2,"8193")&&!settings_edit(&parameters,2,"1.5"));
    assert(!settings_edit(&parameters,3,"13")&&!settings_edit(&parameters,4,"9")&&!settings_edit(&parameters,4,"3601"));
    assert(!settings_edit(&parameters,5,"01m")&&!settings_edit(&parameters,5,"5m\n")&&!settings_edit(&parameters,5,"forever"));
    assert(settings_edit(&parameters,1,"0.65")&&settings_edit(&parameters,2,"3333")&&settings_edit(&parameters,3,"6")&&settings_edit(&parameters,4,"90")&&settings_edit(&parameters,5,"2m"));
    cJSON *view=object();string(view,"model","fixture-model");string(view,"id","fixture-chat");string(view,"title","Controls fixture");string(view,"thinking","off");
    boolean(view,"router_disabled",1);boolean(view,"coding_mode",0);cJSON_AddNumberToObject(view,"context_tokens",8192);
    cJSON *usage=object();cJSON_AddNumberToObject(usage,"used_tokens",600);boolean(usage,"estimated",1);cJSON_AddItemToObject(view,"context_usage",usage);
    cJSON_AddItemToObject(view,"generation_settings",settings_json(&parameters));cJSON *turns=cJSON_CreateArray();
    cJSON_AddItemToArray(turns,turn("original prompt",'a',0,1));cJSON_AddItemToArray(turns,turn("newer prompt",'b',1,0));cJSON_AddItemToObject(view,"turns",turns);
    Request opened={.kind=OPEN,.status=200};char *encoded=cJSON_PrintUnformatted(view);cJSON_Delete(view);
    assert(buffer_append(&opened.response,encoded,strlen(encoded),PB_RESPONSE_LIMIT));free(encoded);
    snprintf(chat_id,sizeof(chat_id),"fixture-chat");snprintf(server,sizeof(server),"http://127.0.0.1:9");
    complete_request(&opened);buffer_free(&opened.response);
    assert(router_disabled&&!router_override&&thinking_mode==2&&context_used==600&&context_tokens==8192);
    cJSON *created=new_chat_payload("reader-chat");assert(!strcmp(json_string(created,"id"),"reader-chat")&&cJSON_IsObject(cJSON_GetObjectItemCaseSensitive(created,"generation_settings")));cJSON_Delete(created);
    created=new_chat_payload("");assert(!cJSON_HasObjectItem(created,"id"));cJSON_Delete(created);
    assert(parameters.max_tool_iterations==6&&parameters.timeout==90&&!strcmp(parameters.keep_alive,"2m"));
    snprintf(draft,sizeof(draft),"new prompt");cJSON *payload=request_payload(0);
    assert(json_bool(payload,"router_disabled")&&!json_bool(payload,"think")&&!strcmp(json_string(payload,"device"),"cpu"));
    assert(number(payload,"context_tokens")==8192&&!strcmp(json_string(payload,"message"),"new prompt"));
    const cJSON *settings=cJSON_GetObjectItemCaseSensitive(payload,"generation_settings");assert(number(settings,"max_output_tokens")==3333&&number(settings,"max_tool_iterations")==6&&number(settings,"timeout")==90);
    assert(!strcmp(json_string(settings,"keep_alive"),"2m"));cJSON_Delete(payload);draft[0]=0;
    assert(select_saved_turn(0));payload=request_payload(1);
    assert(!json_bool(payload,"router_disabled")&&number(payload,"retry_turn")==0);
    assert(strlen(json_string(payload,"retry_key"))==64&&!cJSON_HasObjectItem(payload,"images")&&!cJSON_HasObjectItem(payload,"message")&&!cJSON_HasObjectItem(payload,"coding_mode"));cJSON_Delete(payload);
    menu_mode=0;choose_menu(12);assert(!router_disabled&&router_override);assert(select_saved_turn(1));payload=request_payload(1);
    assert(!json_bool(payload,"router_disabled"));cJSON_Delete(payload); /* explicit user override beats saved On */
    /* Reopening, model/thinking reloads and active-run metadata must not undo
       an explicit local router choice. Persist that choice across launches. */
    router_override=0;router_disabled=1;load_settings();assert(router_override&&!router_disabled);
    cJSON *reload=cJSON_Duplicate(chat,1);cJSON_ReplaceItemInObjectCaseSensitive(reload,"router_disabled",cJSON_CreateTrue());
    cJSON *active=object();string(active,"id","old-enabled-run");boolean(active,"router_disabled",1);cJSON_AddItemToObject(reload,"generation",active);
    Request reopened={.kind=OPEN,.status=200};char *reload_json=cJSON_PrintUnformatted(reload);cJSON_Delete(reload);
    assert(buffer_append(&reopened.response,reload_json,strlen(reload_json),PB_RESPONSE_LIMIT));free(reload_json);
    complete_request(&reopened);buffer_free(&reopened.response);assert(router_override&&!router_disabled);
    generation[0]=0;stream_reset(&stream);
    assert(select_saved_turn(1));payload=request_payload(1);assert(!json_bool(payload,"router_disabled"));cJSON_Delete(payload);
    snprintf(generation,sizeof(generation),"busy-fixture");choose_menu(12);assert(!router_disabled);generation[0]=0;
    menu_mode=ATTEMPTS;choose_menu(2);assert(selected_turn==0); /* newest-first menu maps back to stable API index */
    setenv("PB_TEST_KEYBOARD","edited fixture",1);begin_edit();assert(editing_turn==0&&!strcmp(draft,"edited fixture"));
    payload=request_payload(1);assert(number(payload,"retry_turn")==0&&!strcmp(json_string(payload,"edited_message"),"edited fixture"));
    assert(!cJSON_HasObjectItem(payload,"message")&&!cJSON_HasObjectItem(payload,"images"));cJSON_Delete(payload);
    assert(!strcmp(json_string(cJSON_GetArrayItem(cJSON_GetObjectItemCaseSensitive(chat,"turns"),0),"instruction"),"original prompt"));
    menu_mode=0;choose_menu(7);assert(editing_turn==-1&&!draft[0]);
    setenv("PB_TEST_KEYBOARD","0.8",1);edit_setting(1);assert(parameters.temperature==0.8);
    setenv("PB_TEST_KEYBOARD","-9",1);edit_setting(1);assert(parameters.temperature==0.8);
    save_settings();settings_default(&parameters);router_disabled=1;load_settings();assert(!router_disabled&&parameters.temperature==0.8&&parameters.max_output_tokens==3333);
    menu_mode=PARAMETERS;choose_menu(6);assert(parameters.max_tool_iterations==4&&parameters.timeout==600);
    configuration=object();boolean(configuration,"coding_workspace",1);menu_mode=0;choose_menu(2);assert(coding&&parameters.max_tool_iterations==12);
    parameters.max_tool_iterations=6;choose_menu(2);choose_menu(2);assert(coding&&parameters.max_tool_iterations==6);
    setenv("PB_TEST_KEYBOARD","4",1);edit_setting(3);choose_menu(2);choose_menu(2);assert(parameters.max_tool_iterations==4);
    open_menu(0,0);int has_router=0,has_connection=0,has_attempts=0;
    for(int i=0;menu[i].type;i++){if(menu[i].index==12)has_router=1;if(menu[i].index==17)has_connection=1;if(menu[i].index==14)has_attempts=1;}
    open_menu(0,MENU_PAGE);
    for(int i=0;menu[i].type;i++)if(menu[i].index==14)has_attempts=1;
    assert(has_router&&has_connection&&has_attempts);
    open_menu(ATTEMPT_ACTIONS,0);int has_branch=0,has_delete=0;
    for(int i=0;menu[i].type;i++){if(menu[i].index==3)has_branch=1;if(menu[i].index==4)has_delete=1;}
    assert(has_branch&&has_delete);
    open_menu(CONFIRM_DELETE_CHAT,0);assert(menu[0].index==2&&menu[1].index==1);choose_menu(2);assert(!busy&&!strcmp(chat_id,"fixture-chat"));
    snprintf(generation,sizeof(generation),"active");attempt_mutation(REMOVE_ATTEMPT);assert(!busy);generation[0]=0;
    assert(!select_saved_turn(200));
    cJSON *saved=cJSON_GetObjectItemCaseSensitive(chat,"turns");
    for(int i=0;i<8;i++)cJSON_AddItemToArray(saved,turn("paged attempt",(char)('c'+i),0,0));
    open_menu(ATTEMPTS,MENU_PAGE);choose_menu(4);assert(selected_turn==0); /* second page uses page-local menu IDs */

    SetPanelType(0);font=OpenFont("LiberationSans",34,1);small=font;display_ready=1;
    int modes[]={0,PARAMETERS,ATTEMPTS,ATTEMPT_ACTIONS,CONFIRM_DELETE_CHAT,CONFIRM_DELETE_ATTEMPT,THINK};
    for(size_t i=0;i<sizeof(modes)/sizeof(modes[0]);i++){
        int old_gpu=gpu;open_menu(modes[i],0);assert(modal==2);
        handler(EVT_POINTERUP,origin_x+menu_x-1,origin_y+menu_y+1);
        assert(!modal&&!busy&&gpu==old_gpu&&!strcmp(chat_id,"fixture-chat"));
        open_menu(modes[i],0);handler(EVT_POINTERUP,origin_x+menu_x+1,origin_y+menu_y-1);assert(!modal);
        open_menu(modes[i],0);handler(EVT_POINTERUP,origin_x+menu_x+menu_w,origin_y+menu_y+1);assert(!modal);
        open_menu(modes[i],0);handler(EVT_POINTERUP,origin_x+menu_x+1,origin_y+menu_y+menu_h);assert(!modal);
    }
    open_menu(0,0);int old_gpu=gpu;
    handler(EVT_POINTERUP,origin_x+menu_x+10,origin_y+menu_y+menu_row/2);assert(!modal&&gpu!=old_gpu);
    open_menu(0,0);handler(EVT_KEYRELEASE,IV_KEY_LEFT,0);assert(!modal);

    handler(EVT_POINTERUP,origin_x+screen_w*5/6,origin_y+ROW+ROW/2);
    assert(pending_ui==PARAMETERS);pending_ui=0;
    handler(EVT_POINTERUP,origin_x+screen_w*3/4,origin_y+ROW*2+ROW/2);
    assert(pending_ui==101);pending_ui=0;
    menu_mode=0;choose_menu(17);assert(pending_ui==100);pending_ui=0;
    cJSON *thinking_turn=cJSON_GetArrayItem(cJSON_GetObjectItemCaseSensitive(chat,"turns"),0);
    string(thinking_turn,"thinking","saved thinking stays visible");rebuild();
    assert(strstr(text,"saved thinking stays visible"));

    /* Select UTF-8 text through actual touch dispatch, copy it, and preserve
       an existing draft when appending. No shell, inference or real clipboard. */
    cJSON_DeleteItemFromObjectCaseSensitive(chat,"generation");
    free(text);text=strdup("abc Привет tail");page=0;follow=0;render(1);
    handler(EVT_POINTERLONG,origin_x+20,origin_y+body_y+2);
    handler(EVT_POINTERDRAG,origin_x+20+StringWidth("abc Привет"),origin_y+body_y+2);
    handler(EVT_POINTERUP,origin_x+20+StringWidth("abc Привет"),origin_y+body_y+2);
    assert(modal==2&&menu_mode==TEXT_ACTIONS);choose_menu(1);
    assert(copied_text&&!strcmp(copied_text,"abc Привет")&&!selection_active);
    connected=1;generation[0]=0;recovery=0;snprintf(draft,sizeof(draft),"existing draft");
    /* Cancelled keyboard leaves the newly appended draft available to edit. */
    unsetenv("PB_TEST_KEYBOARD");
    size_t original_len=strlen(draft);memset(draft,'x',sizeof(draft)-2);draft[sizeof(draft)-2]=0;
    paste_into_write(copied_text);assert(strlen(draft)==sizeof(draft)-2); /* no truncation */
    snprintf(draft,sizeof(draft),"existing draft");assert(original_len==strlen(draft));
    setenv("PB_TEST_KEYBOARD_PRESERVE","1",1);paste_into_write(copied_text);
    assert(!strcmp(draft,"existing draft\nabc Привет"));unsetenv("PB_TEST_KEYBOARD_PRESERVE");
    free(text);text=strdup("stable selection");selection_active=1;selection_anchor=0;selection_end=6;
    rebuild();assert(!strcmp(text,"stable selection"));selection_clear();assert(!selection_active);

    /* Failed/cancelled Wi-Fi setup must never launch a message POST, and
       manual reconnect remains queueable while a worker owns the slot. */
    extern void test_wifi_sleep(void);extern int test_wifi_connections(void);
    test_wifi_sleep();setenv("PB_TEST_WIFI_FAIL","1",1);wifi_retry_after=0;
    int wifi_calls=test_wifi_connections();snprintf(draft,sizeof(draft),"retained offline draft");
    start_request(SEND,"POST","/never-post-offline",object());
    assert(!busy&&!result&&!strcmp(draft,"retained offline draft"));
    assert(test_wifi_connections()==wifi_calls+1);
    assert(!ensure_wifi()&&test_wifi_connections()==wifi_calls+1); /* cooldown */
    busy=1;handler(EVT_POINTERUP,origin_x+screen_w-ROW/2,origin_y+ROW/2);
    assert(pending_ui==102&&!wifi_retry_after&&busy);busy=0;pending_ui=0;
    unsetenv("PB_TEST_WIFI_FAIL");assert(ensure_wifi());
    wifi_calls=test_wifi_connections();assert(ensure_wifi()&&test_wifi_connections()==wifi_calls);
    for(int offset=0;offset<18;offset+=MENU_PAGE){
        open_menu(0,offset);
        for(int i=0;menu[i].type;i++)assert(menu[i].index!=6&&menu[i].index!=8);
        choose_menu(0);
    }

    puts("PocketBook controls passed: settings roundtrip, router override, saved retries/images, edit safety and menu access");return 0;
}
