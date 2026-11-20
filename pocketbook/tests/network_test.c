#include "network.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main(int argc,char **argv){
    if(argc!=3)return 2;
    Request *r=calloc(1,sizeof(*r));if(!r)return 2;
    snprintf(r->server,sizeof(r->server),"%s",argv[1]);snprintf(r->path,sizeof(r->path),"%s",argv[2]);
    snprintf(r->token,sizeof(r->token),"test\nтест");snprintf(r->method,sizeof(r->method),"GET");network_perform(r);
    printf("%ld %d %zu\n",r->status,r->transport_error,r->response.len);request_free(r);return 0;
}
