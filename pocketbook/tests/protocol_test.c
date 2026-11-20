#include "protocol.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static int event(Stream *s,const char *json) {cJSON *o=cJSON_Parse(json);assert(o);int n=stream_event(s,o);cJSON_Delete(o);return n;}
int main(void) {
    char server[512];
    assert(normalize_server("http://192.168.1.10:8080/",server,sizeof(server))&&!strcmp(server,"http://192.168.1.10:8080"));
    assert(normalize_server("https://[::1]:8080",server,sizeof(server)));
    const char *bad[]={"file:///mnt/ext1","javascript:test","http://","http:///host","http://user:pass@host","http://host/path","http://host?token=secret","http://host/#fragment","http://host\nX: y","http://host\\example",NULL};
    for(int i=0;bad[i];i++)assert(!normalize_server(bad[i],server,sizeof(server)));
    char *p=token_header("a\r\nb");assert(p&&!strcmp(p,"X-Ollama-Token: YQ0KYg=="));free(p);
    p=token_header("тест");assert(p&&!strcmp(p,"X-Ollama-Token: 0YLQtdGB0YI="));free(p);
    p=url_component("chat /?#тест");assert(p&&!strcmp(p,"chat%20%2F%3F%23%D1%82%D0%B5%D1%81%D1%82"));free(p);
    Buffer b={0};assert(buffer_append(&b,"abc",3,5));assert(!buffer_append(&b,"def",3,5));assert(!strcmp(b.data,"abc"));buffer_free(&b);
    Stream s={0};
    assert(event(&s,"{\"id\":1,\"type\":\"thinking\",\"data\":\"План\\n\"}")==1);
    assert(event(&s,"{\"id\":2,\"type\":\"content\",\"data\":\"partial\"}")==1);
    assert(event(&s,"{\"id\":2,\"type\":\"content\",\"data\":\"partial\"}")==0);
    assert(!strcmp(s.answer,"partial")&&s.cursor==2);
    event(&s,"{\"type\":\"heartbeat\",\"data\":{}}");assert(s.cursor==2);
    event(&s,"{\"id\":3,\"type\":\"context_required\",\"data\":{\"request_id\":\"decision\"}}");assert(!strcmp(s.context_id,"decision"));
    event(&s,"{\"id\":4,\"type\":\"context_resolved\",\"data\":{}}");assert(!s.context_id[0]);
    event(&s,"{\"id\":5,\"type\":\"generation_restart\",\"data\":{}}");assert(!s.answer&&!s.thinking);
    event(&s,"{\"id\":6,\"type\":\"content\",\"data\":\"unfinished\"}");
    event(&s,"{\"id\":7,\"type\":\"done\",\"data\":{\"success\":false,\"answer\":\"incomplete saved\"}}");assert(s.terminal&&!s.success&&!strcmp(s.answer,"incomplete saved"));
    stream_reset(&s);assert(s.cursor==0&&!s.answer&&!s.terminal);
    event(&s,"{\"id\":1,\"type\":\"context_usage\",\"data\":{\"used_tokens\":1200,\"context_tokens\":8192,\"estimated\":true}}");assert(s.context_used==1200&&s.context_tokens==8192&&s.context_estimated);
    event(&s,"{\"id\":2,\"type\":\"metrics\",\"data\":{\"prompt_tokens\":1234,\"generated_tokens\":77,\"elapsed_seconds\":20.5,\"generation_tokens_per_second\":3.2}}");assert(s.metrics_received&&s.prompt_tokens==1234&&s.generated_tokens==77&&s.elapsed_seconds==20.5&&s.generation_rate==3.2);
    stream_reset(&s);assert(!s.context_tokens&&!s.metrics_received);
    event(&s,"{\"id\":1,\"type\":\"done\",\"data\":{\"success\":true,\"answer\":\"finished\"}}");assert(s.terminal&&s.success);stream_reset(&s);
    s.answer=malloc(PB_TEXT_LIMIT+1);assert(s.answer);memset(s.answer,'x',PB_TEXT_LIMIT);s.answer[PB_TEXT_LIMIT]=0;
    assert(event(&s,"{\"id\":1,\"type\":\"content\",\"data\":\"x\"}")==-1);assert(s.cursor==0);stream_reset(&s);
    cJSON *chat=cJSON_Parse("{\"turns\":[{\"instruction\":\"request\",\"answer\":\"partial\",\"thinking\":\"retained thinking\",\"error\":\"cancelled\",\"success\":false,\"model\":\"fake\",\"active_branch\":true}]}");
    p=chat_transcript(chat,0);assert(strstr(p,"[Incomplete] cancelled")&&!strstr(p,"retained thinking"));free(p);
    p=chat_transcript(chat,1);assert(strstr(p,"retained thinking"));free(p);
    cJSON *turn=cJSON_GetArrayItem(cJSON_GetObjectItemCaseSensitive(chat,"turns"),0);
    cJSON *traces=cJSON_Parse("[{\"tool\":\"workspace_files\",\"status\":\"ok\",\"workspace\":{\"operation\":\"create\",\"path\":\"game.py\",\"diff\":\"+print(1)\"}}]");
    cJSON_AddItemToObject(turn,"tool_trace",traces);
    p=chat_transcript(chat,0);assert(strstr(p,"workspace_files | ok")&&strstr(p,"create game.py")&&strstr(p,"+print(1)"));free(p);cJSON_Delete(chat);
    puts("PocketBook protocol checks passed");return 0;
}
