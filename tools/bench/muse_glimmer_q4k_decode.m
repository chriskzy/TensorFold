#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <math.h>
struct Args { uint32_t K,N,rows,x_stride,y_stride; };
static uint32_t state=0xd5318f26u;
static uint32_t rnd(void){state^=state<<13;state^=state>>17;state^=state<<5;return state;}
static uint16_t bf(float x){uint32_t a;memcpy(&a,&x,4);a+=0x7fff+((a>>16)&1);return a>>16;}
static float unbf(uint16_t x){uint32_t a=(uint32_t)x<<16;float f;memcpy(&f,&a,4);return f;}
static float halfp(const uint8_t *p){uint16_t bits=(uint16_t)p[0]|(uint16_t)p[1]<<8;_Float16 z;memcpy(&z,&bits,2);return(float)z;}
static double now(clockid_t c){struct timespec t;clock_gettime(c,&t);return t.tv_sec+t.tv_nsec/1e9;}
static float oracle(const uint8_t *row,const uint16_t *x,unsigned K){
 float a[32]={0};for(unsigned b=0;b<K/256;b++){const uint8_t *p=row+b*144;float d=halfp(p),m0=halfp(p+2);
 for(unsigned j=0;j<8;j++){unsigned sc,m;
 if(j<4){sc=p[4+j]&63;m=p[8+j]&63;}else {sc=(p[8+j]&15)|((p[j]>>6)<<4);m=(p[8+j]>>4)|((p[4+j]>>6)<<4);}
 float dl=d*(float)sc,ml=m0*(float)m;
 for(unsigned l=0;l<32;l++){unsigned v=p[16+32*(j>>1)+l],q=j&1?v>>4:v&15;
 float w=dl*(float)q-ml;a[l]=a[l]+w*unbf(x[b*256+j*32+l]);}}}
 for(unsigned j=16;j;j>>=1)for(unsigned l=0;l<j;l++)a[l]=a[l]+a[l+j]; return a[0];
}
int main(int argc,char **argv){ @autoreleasepool {
 if(argc<2||argc>3)return 2;BOOL full=argc==3&&!strcmp(argv[2],"--full");id<MTLDevice> dev=MTLCreateSystemDefaultDevice();if(!dev)return 3; NSError *err=nil;
 id<MTLLibrary> lib=[dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]] error:&err];if(!lib){NSLog(@"%@",err);return 4;}
 id<MTLCommandQueue> q=[dev newCommandQueue];NSArray *names=@[@"mg_q4k_gemv_bf16_r1",@"mg_q4k_decode_bf16_p2",@"mg_q4k_decode_bf16_p4"];
 unsigned parts[]={1,2,4};NSMutableArray *ps=[NSMutableArray array];for(NSString *name in names){id<MTLFunction> f=[lib newFunctionWithName:name];id<MTLComputePipelineState> p=[dev newComputePipelineStateWithFunction:f error:&err];if(!p||p.maxTotalThreadsPerThreadgroup<128){NSLog(@"%@ %@",name,err);return 5;}[ps addObject:p];}
 const uint32_t cases[][2]={{256,1},{256,3},{512,7},{768,31},{6656,256},{6656,2048},{6656,4095},{6656,4096},{6656,4097},{6656,8192},{6656,19968},{19968,6655},{19968,6656},{19968,6657},{6656,202048}};
 unsigned count=sizeof(cases)/sizeof(cases[0]);if(!full)count--;
 for(unsigned c=0;c<count;c++){@autoreleasepool{
 struct Args a={cases[c][0],cases[c][1],1,cases[c][0]+32,cases[c][1]+3};
 size_t nw=(size_t)a.N*(a.K/256)*144,nx=a.x_stride,ny=a.y_stride;
 id<MTLBuffer> w=[dev newBufferWithLength:nw options:MTLResourceStorageModeShared],x=[dev newBufferWithLength:2*nx options:MTLResourceStorageModeShared];
 if(!w||!x)return 6;
 uint8_t *wd=w.contents;for(size_t i=0;i<nw;i++)wd[i]=(uint8_t)rnd();
 for(size_t i=0;i<nw;i+=144){uint16_t d=(3+rnd()%8)<<10|(rnd()&1023),m=(3+rnd()%8)<<10|(rnd()&1023);memcpy(wd+i,&d,2);memcpy(wd+i+2,&m,2);}
 uint16_t *xd=x.contents;for(size_t i=0;i<nx;i++)xd[i]=bf(((int32_t)(rnd()%2048)-1024)/256.f);
 for(unsigned mode=0;mode<1;mode++){@autoreleasepool{
 size_t bytes=(mode?4:2)*ny; id<MTLBuffer> y=[dev newBufferWithLength:bytes options:MTLResourceStorageModeShared],ref=[dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];if(!y||!ref)return 6;
 for(int round=-1;round<16;round++)for(unsigned k=0;k<3;k++){@autoreleasepool{
 unsigned i=3*mode+(round<0?k:(k+round)%3);id<MTLBuffer> out=(round<0&&i==3*mode)?ref:y;
 memset(out.contents,0xA5,bytes);id<MTLCommandBuffer> cb=[q commandBuffer];id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];
 [e setComputePipelineState:ps[i]];[e setBuffer:x offset:0 atIndex:0];[e setBuffer:w offset:0 atIndex:1];[e setBuffer:out offset:0 atIndex:2];[e setBytes:&a length:sizeof(a) atIndex:3];
 unsigned g=4*parts[i];[e dispatchThreadgroups:MTLSizeMake((a.N+g-1)/g,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];[e endEncoding];double begin=now(CLOCK_MONOTONIC_RAW);[cb commit];[cb waitUntilCompleted];double elapsed=now(CLOCK_MONOTONIC_RAW)-begin;
 if(cb.status!=MTLCommandBufferStatusCompleted){NSLog(@"%@",cb.error);return 7;}
 if(out!=ref&&memcmp(ref.contents,out.contents,bytes)!=0){fprintf(stderr,"mismatch c=%u variant=%u\n",c,i);return 8;}
 uint8_t *o=out.contents;for(size_t j=(mode?4:2)*a.N;j<bytes;j++)if(o[j]!=0xA5)return 9;
 if(round<0&&out==ref)for(unsigned sample=0;sample<(c<4?a.N:17u);sample++){unsigned n=c<4?sample:(sample==16?a.N-1:(unsigned)((uint64_t)sample*(a.N-1)/16));{float f=oracle(wd+n*(a.K/256)*144,xd,a.K);if(mode){float got=((float*)o)[n];if(memcmp(&f,&got,4)!=0)return 10;}else if(((uint16_t*)o)[n]!=bf(f))return 10;}}
 if(round>=0)printf("%u,%u,%s,%d,%s,%.6f,%.6f\n",a.K,a.N,mode?"f32":"bf16",round,[names[i] UTF8String],(cb.GPUEndTime-cb.GPUStartTime)*1000,elapsed*1000);fflush(stdout);
 }}
 }}
 }}
 return 0; }}
