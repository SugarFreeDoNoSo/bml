#pragma once
// A bounded, explicit list of history probes on one immutable local bank.
// Each trial gets a new model context, KV, recurrent state and private files.
void probes(llama_model *model,Cluster &cluster,const char *path) {
    check(cluster.local && !getenv("BMLX_SERVICE") && getenv("BMLX_REPLAY"),"probe series mode");
    std::ifstream schedule(path);
    int id=0;
    while (schedule>>std::ws && !schedule.eof()) {
        int first,lanes,steps,threads,prompt;
        std::string name;
        check((schedule>>first>>lanes>>steps>>threads>>prompt>>name) && id<64 &&
              !name.empty() && name[0]=='/' && prompt>=-1,"probe schedule");
        check(!setenv("BMLX_REPLAY_DUMP",(name+".rp").c_str(),1),"probe path");
        if (prompt>=0) {
            check(!setenv("BMLX_LAYER_DUMP",(name+".layers").c_str(),1) &&
                  !setenv("BMLX_TRACE_PROMPT",std::to_string(prompt).c_str(),1),"probe files");
        } else {
            unsetenv("BMLX_LAYER_DUMP");
            unsetenv("BMLX_TRACE_PROMPT");
        }
        trial(model,cluster,id++,first,lanes,steps,8,1,threads,1);
        observation.close();
    }
    check(schedule.eof() && id,"empty probe schedule");
}
