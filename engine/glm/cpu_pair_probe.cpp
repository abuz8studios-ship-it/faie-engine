#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <cstring>
#include <cstdio>
#include <cmath>
#include <chrono>
#include <vector>
#include <omp.h>
#include "faie_glm_loader.h"
#include "glm_cpu.h"
int main() {
 FgModel model; std::vector<std::string> paths;
 for(int i=1;i<=4;++i) paths.push_back("E:\\ABU\\MODELS\\llm\\glm-5.3-flash-uncensored\\Q3_K_M_fixed\\GLM-5.3-Flash-Uncensored-Q3_K_M-0000"+std::to_string(i)+"-of-00004.gguf");
 if(!model.open(paths)) return 1;
 auto g=model.find("blk.3.ffn_gate_exps.weight"),u=model.find("blk.3.ffn_up_exps.weight"),d=model.find("blk.3.ffn_down_exps.weight");
 if(!g||!u||!d) return 2;
 GlmCpuLayer layer{model.bytes(g),model.bytes(u),model.bytes(d)};
 std::vector<float> x(4096),y(4096),h(GLM_CPU_ROWS*8*2048),ref;
 for(int i=0;i<4096;++i)x[i]=sinf(i*0.01f)*0.1f;
 int sel[GLM_CPU_ROWS][8]={}; float wt[GLM_CPU_ROWS][8]={}; unsigned miss[GLM_CPU_ROWS]={15};
 for(int k=0;k<4;++k)wt[0][k]=0.25f;
 // Warm the same 128 experts before comparing thread counts, excluding disk IO from timings.
 volatile unsigned warm=0;
 for(auto region : std::vector<std::pair<const uint8_t*,size_t>>{{layer.gate,128ull*2048*16*110},{layer.up,128ull*2048*16*110},{layer.down,128ull*4096*8*144}})
  for(size_t offset=0;offset<region.second;offset+=4096)warm+=region.first[offset];
 printf("warm checksum=%u\n",warm);
 omp_set_dynamic(0);
 std::vector<float> samples(192*4096);
 for(int trial=0;trial<4;++trial) {
  const int threads=24; const int mode=(trial==1 || trial==2)?1:0;
  _putenv_s("G2_CPU_PAIR",mode?"1":"0");
  omp_set_num_threads(threads);
  for(int k=0;k<4;++k)sel[0][k]=k;
  glm_cpu_rows(layer,1,miss,sel,wt,x.data(),y.data(),h.data());
  if(ref.empty())ref=y; else if(memcmp(ref.data(),y.data(),4096*sizeof(float))) {puts("FAIL thread-count output mismatch");return 3;}
  auto start=std::chrono::steady_clock::now(); double checksum=0;
  for(int j=0;j<192;++j) {
   for(int k=0;k<4;++k)sel[0][k]=(j*13+k*7)%128;
   glm_cpu_rows(layer,1,miss,sel,wt,x.data(),y.data(),h.data()); checksum+=y[j%4096];
   if(trial==0)memcpy(samples.data()+j*4096,y.data(),4096*sizeof(float));
   else if(memcmp(samples.data()+j*4096,y.data(),4096*sizeof(float))){printf("FAIL paired CPU output mismatch at job %d\n",j);return 5;}
  }
  double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
  printf("trial=%d pair=%d threads=%d jobs=192 ms/job=%.4f checksum=%.9g bit_exact=PASS\n",trial,mode,threads,seconds*1000/192,checksum);fflush(stdout);
 }
}

