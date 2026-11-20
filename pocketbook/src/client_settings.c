#include "client_settings.h"
#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
void settings_default(ClientSettings *s){
    *s=(ClientSettings){.temperature=0,.max_output_tokens=2048,.max_tool_iterations=4,.timeout=600};
    snprintf(s->keep_alive,sizeof(s->keep_alive),"5m");
}
int settings_edit(ClientSettings *s,int field,const char *value){
    if(!value||!*value)return 0;
    if(field==5){
        if(strlen(value)>=sizeof(s->keep_alive))return 0;
        if(strcmp(value,"0")&&strcmp(value,"-1")){
            const char *p=value;if(*p<'1'||*p>'9')return 0;
            while(isdigit((unsigned char)*p))p++;
            if(strcmp(p,"ms")&&strcmp(p,"s")&&strcmp(p,"m")&&strcmp(p,"h"))return 0;
        }
        snprintf(s->keep_alive,sizeof(s->keep_alive),"%s",value);return 1;
    }
    if(isspace((unsigned char)*value))return 0;
    char *end;errno=0;double n=strtod(value,&end);
    if(errno||*end||!isfinite(n))return 0;
    if(field==1){if(n<0||n>2)return 0;s->temperature=n;return 1;}
    if(n!=floor(n))return 0;
    if(field==2&&n>=1&&n<=8192)s->max_output_tokens=(int)n;
    else if(field==3&&n>=1&&n<=12)s->max_tool_iterations=(int)n;
    else if(field==4&&n>=10&&n<=3600)s->timeout=(int)n;
    else return 0;
    return 1;
}
void settings_restore(ClientSettings *s,const cJSON *o){
    settings_default(s);
    const char *names[]={"temperature","max_output_tokens","max_tool_iterations","timeout","keep_alive"};
    for(int i=0;i<5;i++){
        const cJSON *v=cJSON_GetObjectItemCaseSensitive(o,names[i]);char text[80];
        if(cJSON_IsNumber(v)){snprintf(text,sizeof(text),"%.17g",v->valuedouble);settings_edit(s,i+1,text);}
        else if(cJSON_IsString(v)&&i==4)settings_edit(s,5,v->valuestring);
    }
}
cJSON *settings_json(const ClientSettings *s){
    cJSON *o=cJSON_CreateObject();cJSON_AddNumberToObject(o,"temperature",s->temperature);
    cJSON_AddNumberToObject(o,"max_output_tokens",s->max_output_tokens);
    cJSON_AddNumberToObject(o,"max_tool_iterations",s->max_tool_iterations);
    cJSON_AddNumberToObject(o,"timeout",s->timeout);cJSON_AddStringToObject(o,"keep_alive",s->keep_alive);return o;
}
