from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from langchain_core.language_models.llms import LLM
from typing import Optional, List, Any
import torch

class CustomLLM(LLM):
    model: Any
    tokenizer: Any

    # Allows Pydantic/LangChain to accept non-standard Python objects
    # like HuggingFace models and tokenizers without validation errors.
    class Config:
        arbitrary_types_allowed = True

    @property
    def _llm_type(self) -> str:add
        return "custom"

    def _call(
        self,
        prompt: str,
        stop: Optional[List[str]] = None
    ) -> str:
        messages = [{"role": "user", "content": prompt}]

        tokenized = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True, # Adds the assistant generation marker to the prompt so the model knows it should generate the assistant's response next.
            return_tensors="pt"
        )
        # Newer transformers may return a BatchEncoding instead of a raw tensor
        input_ids = (tokenized.input_ids if hasattr(tokenized, "input_ids") else tokenized).to(self.model.device)
        attention_mask = torch.ones_like(input_ids)

        with torch.no_grad():
            outputs = self.model.generate(
                input_ids,
                attention_mask=attention_mask,
                max_new_tokens=512,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        return self.tokenizer.decode(
            outputs[0][input_ids.shape[-1]:],   # new tokens only
            skip_special_tokens=True
        )

class LLMService:
    def __init__(self, model_path):
        self.model_path = model_path
        
    def load_llm_model(self):

        # quantization_config = BitsAndBytesConfig(
        #     load_in_4bit=True,
        #     bnb_4bit_compute_dtype=torch.float16,
        #     bnb_4bit_quant_type="nf4",
        #     bnb_4bit_use_double_quant=True
        # )

        autotokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            trust_remote_code=True,
            local_files_only=True
        )

        if autotokenizer.pad_token is None:
            autotokenizer.pad_token = autotokenizer.eos_token

        # self.model = AutoModelForCausalLM.from_pretrained(
        #     self.model_path,
        #     device_map="auto",
        #     dtype=torch.float16,
        #     trust_remote_code=True,
        #     local_files_only=True,
        #     quantization_config=quantization_config
        # )

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            device_map="mps",
            torch_dtype=torch.float16,
            trust_remote_code=True,
            local_files_only=True
        )

        self.model.eval()

        # Wrap in custom Langchain LLM
        self.llm = CustomLLM(
            model = self.model,
            tokenizer = autotokenizer
        )

        return self

# services/llm_service.py
_service = None

def get_llm_service(model_path: str = None) -> LLMService:
    global _service
    if _service is None:
        if model_path is None:
            raise ValueError("model_path must be provided on the first call to get_llm_service()")
        _service = LLMService(model_path=model_path).load_llm_model()
    return _service