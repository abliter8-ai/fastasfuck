#include "formats/convert_qwen35moe.hpp"
#include "tools/convert_common.hpp"

int main(int argc, char **argv) {
    return faf::tools::run_convert_main("convert_qwen35moe", argc, argv, [](faf::ConvertOptions &o) {
        faf::Qwen35MoeTextConfig tc;
        faf::MiniCpmVisionConfig vc;
        o.mtp = false;  // qwen35moe checkpoints in this path have no MTP tensors
        const std::string path = o.src_dir + "/config.json";
        if (std::filesystem::exists(path)) {
            const faf::json::Value cfg = faf::tools::read_config_json(path);
            const faf::json::Value *t = cfg.find("text_config");
            if (!t || !t->is_object()) t = cfg.find("llm_config");
            if (!t || !t->is_object()) t = &cfg;
            if (const faf::json::Value *v = t->find("num_experts_per_tok"); v && v->is_int())
                tc.top_k = v->as_int("num_experts_per_tok");
            if (const faf::json::Value *v = t->find("max_position_embeddings"); v && v->is_int())
                tc.trained_positions = v->as_int("max_position_embeddings");
            if (const faf::json::Value *v = t->find("partial_rotary_factor"); v && v->is_number())
                tc.partial_rotary_factor = (float)v->as_double("partial_rotary_factor");
            if (const faf::json::Value *v = t->find("rms_norm_eps"); v && v->is_number())
                tc.rms_norm_eps = (float)v->as_double("rms_norm_eps");
            if (const faf::json::Value *v = t->find("hidden_size"); v && v->is_int())
                vc.out_hidden_size = v->as_int("hidden_size");
            if (const faf::json::Value *rp = t->find("rope_parameters"); rp && rp->is_object()) {
                if (const faf::json::Value *v = rp->find("rope_theta"); v && v->is_number())
                    tc.rope_theta = (float)v->as_double("rope_parameters.rope_theta");
                if (const faf::json::Value *v = rp->find("partial_rotary_factor"); v && v->is_number())
                    tc.partial_rotary_factor = (float)v->as_double("rope_parameters.partial_rotary_factor");
            }
            if (const faf::json::Value *vcfg = cfg.find("vision_config"); vcfg && vcfg->is_object()) {
                vc.present = true;
                vc.raw_json = vcfg->dump();
                if (const faf::json::Value *v = vcfg->find("num_hidden_layers"); v && v->is_int())
                    vc.depth = v->as_int("num_hidden_layers");
                if (const faf::json::Value *v = vcfg->find("hidden_size"); v && v->is_int())
                    vc.hidden_size = v->as_int("hidden_size");
                if (const faf::json::Value *v = vcfg->find("num_attention_heads"); v && v->is_int())
                    vc.num_heads = v->as_int("num_attention_heads");
                if (const faf::json::Value *v = vcfg->find("intermediate_size"); v && v->is_int())
                    vc.intermediate_size = v->as_int("intermediate_size");
                if (const faf::json::Value *v = vcfg->find("patch_size"); v && v->is_int())
                    vc.patch_size = v->as_int("patch_size");
                if (const faf::json::Value *v = vcfg->find("image_size"); v && v->is_int())
                    vc.image_size = v->as_int("image_size");
                if (const faf::json::Value *v = vcfg->find("insert_layer_id"); v && v->is_int())
                    vc.insert_layer_id = v->as_int("insert_layer_id");
                if (const faf::json::Value *v = vcfg->find("layer_norm_eps"); v && v->is_number())
                    vc.layer_norm_eps = (float)v->as_double("layer_norm_eps");
            }
        }
        faf::convert_qwen35moe(o, tc, vc);
    });
}
