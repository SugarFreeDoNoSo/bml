#pragma once
#include "check.hpp"
#include <algorithm>
#include <deque>
#include <string>
#include <vector>

namespace bmlx {
struct Ticket {
    int slot, generation, id;
};
struct Request {
    int id, arrival, prompt, limit, cancel;
    std::string scope;
    int lane=-1, generation=0, position=0, masked=0;
    double arrived=0, admitted=-1;
    std::string terminal;
    std::vector<int> input, output;
    std::vector<double> times;
};
struct Admission {
    int capacity, patience;
    std::vector<int> owners, generations;
    std::deque<int> pending;
    std::vector<Request> jobs;
    int next=0, retired=0;
    Admission(int slots,int queue,int wait):capacity(queue),patience(wait) {
        check(slots>=1 && slots<=4 && queue>=0 && queue<=256 && wait>=0 && wait<=8192,"service limits");
        owners.assign(slots,-1);
        generations.resize(slots);
    }
    void add(int arrival,int prompt,int limit,int cancel,std::string scope) {
        check(jobs.size()<1024 && arrival>=0 && arrival<=8192 &&
              (jobs.empty() || jobs.back().arrival<=arrival) && prompt>=0 && prompt<=4 &&
              limit>0 && limit<=2048 && (cancel==-1 || cancel>=arrival) &&
              !scope.empty() && scope.size()<=64,"service request");
        Request q{};
        q.id=int(jobs.size()); q.arrival=arrival; q.prompt=prompt; q.limit=limit;
        q.cancel=cancel; q.scope=scope;
        jobs.push_back(q);
    }
    Ticket ticket(int lane) const {return {lane,generations.at(lane),owners.at(lane)};}
    Request &resolve(Ticket t) {
        check(t.id>=0 && t.slot>=0 && t.slot<int(owners.size()) && owners[t.slot]==t.id &&
              generations[t.slot]==t.generation,"late or stale service ticket");
        return jobs.at(t.id);
    }
    void end(Request &q,const char *reason) {
        check(q.terminal.empty(),"duplicate service completion");
        q.terminal=reason;
        ++retired;
    }
    template<class Clear>
    void finish(Ticket t,const char *reason,Clear clear) {
        auto &q=resolve(t);
        clear(t.slot);
        owners[t.slot]=-1;
        end(q,reason);
    }
    template<class Clear>
    void admit(int round,double stamp,Clear clear) {
        for (int i=0;i<int(owners.size());i++) if (owners[i]>=0 &&
            jobs[owners[i]].cancel==round) finish(ticket(i),"cancelled",clear);
        auto it=pending.begin();
        while (it!=pending.end()) {
            auto &q=jobs[*it];
            if (q.cancel==round || round-q.arrival>patience) {
                end(q,q.cancel==round?"cancelled":"timeout");
                it=pending.erase(it);
            } else ++it;
        }
        const auto room=capacity+std::count(owners.begin(),owners.end(),-1);
        while (next<int(jobs.size()) && jobs[next].arrival==round) {
            auto &q=jobs[next++];
            q.arrived=stamp;
            if (q.cancel==round) end(q,"cancelled");
            else if (int(pending.size())>=room) end(q,"rejected");
            else pending.push_back(q.id);
        }
        for (int i=0;i<int(owners.size()) && !pending.empty();i++) if (owners[i]<0) {
            int id=pending.front();
            pending.pop_front();
            owners[i]=id;
            auto &q=jobs[id];
            q.lane=i;
            q.generation=++generations[i];
            q.admitted=stamp;
        }
    }
    bool done() const {return retired==int(jobs.size());}
};
}
