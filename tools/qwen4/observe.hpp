#pragma once
#include "wire.hpp"
#include <llama.h>
#include <sys/resource.h>
#include <memory>
#include <string>

namespace bmlx {
// One CPU graph per process. Only the scheduler callback and dispatch thread
// zero write observations, separated by the CPU graph's execution barriers.
class Observation {
    using File=std::unique_ptr<FILE,int(*)(FILE*)>;
    File layers_out{nullptr,std::fclose},events{nullptr,std::fclose};
    int target=-1, row=-1, step=-1, trial=-1, process_id=0, stage=0;
    int first_layer=0, end_layer=layers, residuals=0, routes=0;
    double mark=0, begin=0;
    rusage before{};

    static bool observe(ggml_tensor *t,bool ask,void *user) {
        auto &self=*static_cast<Observation*>(user);
        bool residual=self.layers_out && self.row>=0 && !strncmp(t->name,"l_last-",7)
                      && t->name[7] && t->name[7+std::strspn(t->name+7,"0123456789")]=='\0';
        if (ask) {
            if (self.events) self.mark=now();
            return residual || self.events;
        }
        if (self.events) {
            double end=now();
            fprintf(self.events.get(),"OP %d %d %d %.9f %.9f %s %s\n",
                    self.stage,self.trial,self.process_id,self.mark,end,ggml_op_name(t->op),
                    *t->name?t->name:"-");
        }
        if (residual) {
            int layer=std::stoi(t->name+7);
            check(layer==self.first_layer+self.residuals++ && t->type==GGML_TYPE_F32 &&
                  t->ne[0]==width && t->ne[1]==4 && self.row<t->ne[2] && t->ne[3]==1 &&
                  ggml_is_contiguous(t),"residual order or shape");
            auto *data=static_cast<const unsigned char*>(t->data)+self.row*t->nb[2];
            self.write('T',layer,data,width*4*sizeof(float));
        }
        return true;
    }

    void write(char kind,int layer,const void *data,size_t bytes) {
        FILE *f=layers_out.get();
        check(fprintf(f,"%c %d %d %d %d\n",kind,target,step,layer,row)>0 &&
              fwrite(data,1,bytes,f)==bytes,"write layer probe");
    }
public:
    void configure(llama_context_params &cp,int id,int first,int lanes,int part,int cut) {
        stage=part;
        trial=id;
        process_id=0;
        first_layer=part==2?cut:0;
        end_layer=part==1?cut:layers;
        auto open=[&](File &file,const char *path) {
            auto name=std::string(path)+(part==1?".1":part==2?".2":"");
            file.reset(std::fopen(name.c_str(),"wbx"));
            check(file.get(),"cannot create diagnostic file");
        };
        if (auto *path=std::getenv("BMLX_LAYER_DUMP")) {
            auto *choice=std::getenv("BMLX_TRACE_PROMPT");
            check(choice && std::getenv("BMLX_REPLAY"),"layer dump requires forced replay and target");
            target=std::stoi(choice);
            check(target>=first && target<first+lanes,"invalid layer target");
            open(layers_out,path);
        }
        if (!events && std::getenv("BMLX_PROFILE")) open(events,std::getenv("BMLX_PROFILE"));
        if (events || layers_out) {
            cp.cb_eval=observe;
            cp.cb_eval_user_data=this;
        }
    }
    void start(int p,int k,int rows,int first) {
        row=k>0 ? target-first : (p==target && k==0 ? rows-1 : -1);
        step=k;
        residuals=routes=0;
        ++process_id;
        if (events) {
            getrusage(RUSAGE_SELF,&before);
            begin=now();
        }
    }
    void route(int layer,const ggml_tensor *ids,int count) {
        if (!layers_out || row<0) return;
        check(layer==first_layer+routes++ && row<count,"router order or shape");
        auto *data=static_cast<const unsigned char*>(ids->data)+row*ids->nb[1];
        write('X',layer,data,top*sizeof(int32_t));
    }
    void finish(unsigned sequence,int rows) {
        if (layers_out && row>=0)
            check(residuals==end_layer-first_layer && routes==residuals,"missing layer observations");
        if (events) {
            rusage after{};
            getrusage(RUSAGE_SELF,&after);
            auto cpu=[](const rusage &r) {
                return r.ru_utime.tv_sec+r.ru_stime.tv_sec+
                    1.e-6*(r.ru_utime.tv_usec+r.ru_stime.tv_usec);
            };
            fprintf(events.get(),"BATCH %d %d %d %.9f %.9f %d %d %u %.6f %ld %ld %ld\n",
                    stage,trial,process_id,begin,now(),step,rows,sequence,cpu(after)-cpu(before),
                    after.ru_minflt-before.ru_minflt,after.ru_majflt-before.ru_majflt,after.ru_maxrss);
        }
    }
    double selection_begin() const {return events ? now() : 0;}
    void selection_end(double start,int lane,int position) {
        if (events) fprintf(events.get(),"SELECT %d %d %d %.9f %.9f %d %d\n",
                stage,trial,process_id,start,now(),lane,position);
    }
    void close() {
        for (File *f:{&layers_out,&events}) if (*f)
            check(fputs("COMPLETE\n",f->get())>=0 && !ferror(f->get()) &&
                  !fclose(f->release()),"finish observations");
    }
};
static Observation observation;
}
