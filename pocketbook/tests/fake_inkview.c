/* Host-only UI shim; never linked into the reader application. */
#include <inkview.h>
#include <assert.h>
static iv_timerproc timer_cb;
static iv_handler app_handler;
static int in_show, panel_type=-1, orientation;
static int closed,stage,seen_answer,seen_thinking,seen_model;
static int menu_tap_x,menu_tap_y;
static int wifi_ready,wifi_connections,stream_wifi_dropped;
int QueryNetwork(void){return wifi_ready?NET_WIFI|NET_WIFIREADY:NET_WIFI;}
void test_wifi_sleep(void){wifi_ready=0;}
int test_wifi_connections(void){return wifi_connections;}
static ifont fake_font={.height=40};
static int screen_width=1072,screen_height=1448;
static icanvas canvas={.width=1072,.height=1448};
static int clip_x,clip_y,clip_w=1072,clip_h=1448;
static int bound_x,bound_y,bound_w=1072,bound_h=1448,paint_count,control_x,control_y;
static void check_rect(int x,int y,int w,int h){
    assert(w>0&&h>0&&x>=bound_x&&y>=bound_y);
    assert(x+w<=bound_x+bound_w&&y+h<=bound_y+bound_h);
}
icanvas *GetCanvas(void){return &canvas;}
void GetClip(int *x,int *y,int *w,int *h){*x=clip_x;*y=clip_y;*w=clip_w;*h=clip_h;}
void SetClip(int x,int y,int w,int h){clip_x=x;clip_y=y;clip_w=w;clip_h=h;}
void FillArea(int x,int y,int w,int h,int c){(void)c;assert(!in_show&&panel_type==0);check_rect(x,y,w,h);paint_count++;}
int ScreenWidth(void){return screen_width;}int ScreenHeight(void){return screen_height;}
ifont *OpenFont(const char *n,int s,int aa){(void)n;(void)s;(void)aa;return &fake_font;}
void SetFont(const ifont *f,int c){(void)f;(void)c;}
void ClearScreen(void){}void FullUpdate(void){}void PartialUpdate(int x,int y,int w,int h){check_rect(x,y,w,h);}
void DrawRect(int x,int y,int w,int h,int c){(void)c;check_rect(x,y,w,h);}
int StringWidth(const char *s){return (int)strlen(s)*16;}
void DrawString(int x,int y,const char *s){(void)x;(void)y;(void)s;assert(!"Unbounded DrawString must not be used");}
char *DrawTextRect(int x,int y,int w,int h,const char *s,int flags){
    (void)flags;check_rect(x,y,w,h);check_rect(clip_x,clip_y,clip_w,clip_h);
    assert(clip_x>=x&&clip_y>=y&&clip_x+clip_w<=x+w&&clip_y+clip_h<=y+h);
    if(!strcmp(s,"Previous")){control_x=x+w/2;control_y=y+h/2;}
    if(strstr(s,"fixture answer"))seen_answer=1;
    if(strstr(s,"fixture thinking"))seen_thinking=1;
    if(!strcmp(s,"fixture-alt")){
        seen_model=1;
        if(stage==5&&x==36){menu_tap_x=x+w/2;menu_tap_y=y+h/2;}
    }
    if(stage==7&&strstr(s,"Tool router:")){menu_tap_x=x+w/2;menu_tap_y=y+h/2;}
    if(strstr(s,"Ready")&&stage==0)stage=1;
    if(strstr(s,"Ready")&&!strstr(s,"[network]")&&stage==5&&seen_model)stage=6;
    if(strstr(s,"Ready")&&stage>=3&&seen_answer)stage=4;
    return (char *)s+strlen(s);
}
void SetHardTimer(const char *n,iv_timerproc cb,int ms){(void)n;(void)ms;timer_cb=cb;}
void ClearTimer(iv_timerproc cb){if(timer_cb==cb)timer_cb=NULL;}
void CloseApp(void){closed=1;}
void SetPanelType(int type){panel_type=type;}
void SetOrientation(int n){assert(n>=0&&n<=3);orientation=n;}
int GetOrientation(void){return orientation;}
int GetGlobalOrientation(void){return orientation;}
int NetConnect(const char *n){
    (void)n;wifi_connections++;if(getenv("PB_TEST_WIFI_FAIL"))return 0;
    wifi_ready=1;assert(paint_count>0);int before=paint_count;
    icanvas saved=canvas;int x=clip_x,y=clip_y,w=clip_w,h=clip_h;
    /* A native connection popup temporarily switches the graphics context and
       runs nested SHOW/timer callbacks. App drawing must stay suspended. */
    canvas.width=320;canvas.height=400;SetClip(0,0,320,400);
    in_show=1;if(app_handler)app_handler(EVT_SHOW,0,0);in_show=0;
    if(timer_cb){iv_timerproc cb=timer_cb;timer_cb=NULL;cb();}
    assert(paint_count==before);
    canvas=saved;SetClip(x,y,w,h);return 1;
}
void OpenKeyboard(const char *title,char *b,int max,int flags,iv_keyboardhandler cb){(void)title;(void)flags;if(getenv("PB_TEST_KEYBOARD_PRESERVE")){cb(b);return;}const char *value=getenv("PB_TEST_KEYBOARD");snprintf(b,(size_t)max,"%s",value?value:"fixture prompt");cb(b);}
static void show_app(iv_handler h){
    in_show=1;h(EVT_SHOW,0,0);in_show=0;
    assert(timer_cb);iv_timerproc cb=timer_cb;timer_cb=NULL;cb();
}
void InkViewMain(iv_handler h){
    app_handler=h;
    if(getenv("PB_TEST_STARTUP_ONLY")){
        canvas.width=600;canvas.height=800;SetClip(0,0,600,800);
        h(EVT_INIT,0,0);assert(paint_count==0);assert(!timer_cb);
        canvas.width=1072;canvas.height=1448;SetClip(0,0,1072,1448);
        show_app(h);assert(paint_count==1);
        puts("PocketBook startup passed: no INIT/SHOW drawing; paint uses finalized surface");return;
    }
    if(getenv("PB_TEST_LAYOUT_ONLY")){
        int layouts[][6]={{1072,1448,0,0,1072,1448},{1448,1072,0,0,1448,1072},
                         {1072,1448,0,48,1072,1360},{1072,1448,24,60,1000,1280},
                         {600,800,0,0,600,800},{800,600,12,30,776,540},
                         {1072,1448,0,0,600,800}};
        for(size_t i=0;i<sizeof(layouts)/sizeof(layouts[0]);i++){
            screen_width=layouts[i][0];screen_height=layouts[i][1];
            canvas.width=i==6?600:screen_width;canvas.height=i==6?800:screen_height;
            bound_x=layouts[i][2];bound_y=layouts[i][3];bound_w=layouts[i][4];bound_h=layouts[i][5];
            SetClip(bound_x,bound_y,bound_w,bound_h);int before=paint_count;
            if(i){h(EVT_ORIENTATION,0,0);assert(timer_cb);iv_timerproc cb=timer_cb;timer_cb=NULL;cb();}
            else{h(EVT_INIT,0,0);assert(paint_count==before);show_app(h);}
            assert(paint_count>before);
            before=paint_count;h(EVT_POINTERUP,control_x,control_y);
            assert(paint_count>before); /* Hit target follows the inset window. */
            before=paint_count;h(EVT_POINTERUP,bound_x-1,control_y);
            assert(paint_count==before); /* Ignore touches outside the window. */
            assert(clip_x==bound_x&&clip_y==bound_y&&clip_w==bound_w&&clip_h==bound_h);
        }
        puts("PocketBook layout bounds passed: portrait, landscape, inset windows and smaller canvases");return;
    }
    const char *scenario=getenv("PB_TEST_SCENARIO");assert(scenario);
    h(EVT_INIT,0,0);assert(paint_count==0);show_app(h);
    time_t start=time(NULL);
    while(!closed&&time(NULL)-start<35){
        if(timer_cb){iv_timerproc cb=timer_cb;timer_cb=NULL;cb();}
        if(menu_tap_x){int x=menu_tap_x,y=menu_tap_y;menu_tap_x=0;int router=stage==7;h(EVT_POINTERUP,x,y);if(router)stage=8;}
        if(stage==1){h(EVT_POINTERUP,120,180);stage=5;}
        if(stage==6&&!strcmp(scenario,"router")){h(EVT_POINTERUP,800,180);stage=7;}
        if(stage==6||stage==8){
            /* Model/settings restored from this chat; compose and submit once. */
            h(EVT_POINTERUP,660,1320);wifi_ready=0;h(EVT_POINTERUP,950,1320);stage=2;
        }
        if(stage>=2&&seen_thinking&&!stream_wifi_dropped){wifi_ready=0;stream_wifi_dropped=1;}
        if(stage==2&&(!strcmp(scenario,"cancel_early")||seen_thinking)){stage=3;if(!strncmp(scenario,"cancel",6))h(EVT_POINTERUP,950,1320);}
        if(stage==4){h(EVT_KEYRELEASE,IV_KEY_BACK,0);}
        usleep(100000);
    }
    if(!closed||!seen_answer){fprintf(stderr,"UI test failed: stage=%d answer=%d thinking=%d\n",stage,seen_answer,seen_thinking);exit(2);}
    assert(wifi_connections>=2);
    puts("PocketBook native UI simulation passed (Wi-Fi wake before send/recovery)");
}
