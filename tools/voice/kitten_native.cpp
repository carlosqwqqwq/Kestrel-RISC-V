// Build with the OpenVINO Runtime C headers and link openvino_c.
#include <openvino/c/openvino.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

using Bytes = std::vector<unsigned char>;
struct Section { unsigned char *data; size_t size; };

static uint64_t little(const unsigned char *p, unsigned n) {
    uint64_t value = 0;
    for (unsigned i = 0; i < n; ++i) value |= uint64_t(p[i]) << (8 * i);
    return value;
}
static void require(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}
static std::map<std::string, Section> sections(Bytes &b) {
    require(b.size() >= 448 + 10 * 64 + 8, "truncated VQF");
    const auto *h = b.data();
    require(little(h,4)==0x57465146 && little(h+4,4)==8 && little(h+8,4)==16384 &&
            little(h+12,4)==10 && !std::memcmp(h+16,"KITTEN-OV-v1",13), "expected Kitten VQF v8");
    const auto base = little(h+200,8), end = little(h+208,8);
    require(base == 4096 && end == b.size()-8 && base < end, "invalid VQF extent");
    uint64_t hash = UINT64_C(14695981039346656037);
    auto update = [&](size_t start, size_t stop) {
        for (size_t i=start; i<stop; ++i) hash = (hash ^ b[i]) * UINT64_C(1099511628211);
    };
    update(448,448+10*64);
    update(base,end);
    require(hash==little(h+end,8), "VQF checksum mismatch");
    std::map<std::string, Section> result;
    size_t previous = base;
    for (size_t i=0; i<10; ++i) {
        const auto *e=h+448+i*64;
        require(std::memchr(e,0,32)!=nullptr, "invalid section name");
        std::string name(reinterpret_cast<const char*>(e));
        auto off=little(e+48,8), size=little(e+56,8);
        require(off >= previous && off%64==0 && off<=end && size>0 && size<=end-off, "invalid section extent");
        bool ir = name=="kitten.xml" || name=="kitten.bin";
        require(little(e+32,4)==(ir?6:1) && (ir || size==1024), "invalid section type");
        require(result.emplace(name, Section{b.data()+off, size_t(size)}).second, "duplicate section");
        previous=off+size;
    }
    return result;
}
static void check(ov_status_e status) {
    if (status != OK) {
        const char *detail=ov_get_last_err_msg();
        throw std::runtime_error(detail ? detail : ov_get_error_info(status));
    }
}
static void wav(const std::string &path, const float *x, size_t n) {
    require(n && n <= (UINT32_MAX-36)/2, "invalid waveform length");
    Bytes data;
    data.reserve(44+2*n);
    auto tag=[&](const char *s){ data.insert(data.end(), s,s+4); };
    auto put=[&](uint32_t v,int count){ for(int i=0;i<count;++i) data.push_back(v>>(8*i)); };
    tag("RIFF"); put(36+2*n,4); tag("WAVE"); tag("fmt "); put(16,4); put(1,2); put(1,2);
    put(24000,4); put(48000,4); put(2,2); put(16,2); tag("data"); put(2*n,4);
    for(size_t i=0;i<n;++i) {
        require(std::isfinite(x[i]), "nonfinite waveform");
        put(uint16_t(std::lround(std::clamp(x[i]*32768.f,-32768.f,32767.f))),2);
    }
    std::ofstream out(path,std::ios::binary);
    out.write(reinterpret_cast<const char*>(data.data()),data.size());
    out.close();
    require(bool(out), "failed to write WAV");
}
int main(int argc,char **argv) try {
    require(argc==11,"usage: kitten_native --model kitten.vqf --ids 0,50,83,0 --voice expr-voice-2-f --speed 1.0 --out speech.wav");
    std::map<std::string,std::string> args;
    for(int i=1;i<argc;i+=2) args.emplace(argv[i],argv[i+1]);
    const auto &csv=args.at("--ids");
    std::vector<int64_t> ids;
    for(size_t pos=0;;) {
        size_t end=csv.find(',',pos);
        std::string token=csv.substr(pos,end-pos);
        require(!token.empty() && token.find_first_not_of("0123456789")==std::string::npos,"invalid token ID");
        long id=std::stol(token);
        require(id<178 && ids.size()<512,"token ID or sequence length out of range");
        ids.push_back(id);
        if(end==std::string::npos) break;
        pos=end+1;
    }
    require(ids.size()>=3 && ids.front()==0 && ids.back()==0,"expected a framed phoneme sequence");
    size_t used;
    float speed=std::stof(args.at("--speed"),&used);
    require(used==args.at("--speed").size() && std::isfinite(speed) && speed>0,"invalid speed");
    std::ifstream in(args.at("--model"),std::ios::binary|std::ios::ate);
    auto length=in.tellg();
    require(length>0 && length<(1LL<<30),"invalid model file size");
    Bytes bytes(static_cast<size_t>(length));
    in.seekg(0); in.read(reinterpret_cast<char*>(bytes.data()),length);
    require(bool(in),"model read failed");
    auto entries=sections(bytes);
    const auto voice=args.at("--voice");
    require(voice.rfind("expr-voice-",0)==0 && entries.count(voice),"unknown voice");
    auto xml=entries.at("kitten.xml"), bin=entries.at("kitten.bin");
    ov_core_t *core; ov_model_t *model; ov_compiled_model_t *compiled; ov_infer_request_t *request;
    ov_tensor_t *weights,*output;
    int64_t weight_dim=bin.size;
    check(ov_core_create(&core));
    check(ov_tensor_create_from_host_ptr(U8,{1,&weight_dim},bin.data,&weights));
    check(ov_core_read_model_from_memory_buffer(core,reinterpret_cast<char*>(xml.data),xml.size,weights,&model));
    check(ov_core_compile_model(core,model,"CPU",2,&compiled,"INFERENCE_PRECISION_HINT","f32"));
    check(ov_compiled_model_create_infer_request(compiled,&request));
    auto bind=[&](const char *name,ov_element_type_e type,std::vector<int64_t> shape,void *data){
        ov_tensor_t *t;
        check(ov_tensor_create_from_host_ptr(type,{int64_t(shape.size()),shape.data()},data,&t));
        check(ov_infer_request_set_tensor(request,name,t));
        ov_tensor_free(t);
    };
    bind("input_ids",I64,{1,int64_t(ids.size())},ids.data());
    bind("style",F32,{1,256},entries.at(voice).data);
    bind("speed",F32,{1},&speed);
    check(ov_infer_request_infer(request));
    check(ov_infer_request_get_tensor(request,"waveform",&output));
    void *samples; size_t count;
    check(ov_tensor_data(output,&samples)); check(ov_tensor_get_size(output,&count));
    wav(args.at("--out"),static_cast<float*>(samples),count);
    ov_tensor_free(output); ov_infer_request_free(request); ov_compiled_model_free(compiled);
    ov_model_free(model); ov_tensor_free(weights); ov_core_free(core);
    return 0;
} catch (const std::exception &e) {
    std::cerr << "kitten_native: " << e.what() << '\n';
    return 1;
}
