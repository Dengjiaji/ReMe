"""ReMe classes for simplified configuration and execution."""

from .core.application import Application
from .core.config import ReMeConfigParser
from .core.context import C
from .core.embedding import BaseEmbeddingModel
from .core.enumeration import Role
from .core.llm import BaseLLM
from .core.schema import Message
from .core.utils import singleton
from .core.vector_store import BaseVectorStore

from .mem_agent.wk import ReMeSummarizerWk, PersonalSummarizerWk, ReMeRetrieverWk
from .mem_tool.wk import (
    AddMemory,
    DeleteMemory,
    ReadHistory,
    SummaryAndHandsOff,
    UpdateMemory,
    VectorRetrieveMemory
)

@singleton
class ReMe(Application):
    """Simplified ReMe application that auto-initializes the service context."""

    def __init__(
        self,
        *args,
        llm_api_key: str | None = None,
        llm_api_base: str | None = None,
        embedding_api_key: str | None = None,
        embedding_api_base: str | None = None,
        enable_logo: bool = True,
        llm: dict | None = None,
        embedding_model: dict | None = None,
        vector_store: dict | None = None,
        token_counter: dict | None = None,
        **kwargs,
    ):
        super().__init__(
            *args,
            llm_api_key=llm_api_key,
            llm_api_base=llm_api_base,
            embedding_api_key=embedding_api_key,
            embedding_api_base=embedding_api_base,
            service_config=None,
            parser=ReMeConfigParser,
            config_path=None,
            enable_logo=enable_logo,
            llm=llm,
            embedding_model=embedding_model,
            vector_store=vector_store,
            token_counter=token_counter,
            **kwargs,
        )

        C.initialize_service_context()

        self.llm: BaseLLM = C.get_llm("default")
        self.vector_store: BaseVectorStore = C.get_vector_store("default")
        self.embedding_model: BaseEmbeddingModel = C.get_embedding_model("default")

    @staticmethod
    def get_llm(name: str) -> BaseLLM:
        return C.get_llm(name)

    @staticmethod
    def _prepare_messages(messages: list[dict | Message], user_id: str, assistant_id: str):
        if not messages:
            return []

        messages = [Message(**m) if isinstance(m, dict) else m for m in messages]
        for message in messages:
            if message.role is Role.USER and user_id:
                message.name = user_id
            elif message.role is Role.ASSISTANT and assistant_id:
                message.name = assistant_id
        return messages

    async def summary_wk(
            self,
            messages: list[dict],
            description: str = "",
            user_id: str = "",
            assistant_id: str = "",
            **kwargs,
    ):
        """Summarizes messages using V2 workflow with simplified tools."""

        if user_id:

            meta_memories = [
                {
                    "memory_type": "personal",
                    "memory_target": user_id,
                },
            ]

            messages = self._prepare_messages(messages, user_id, assistant_id)

            personal_summarizer_v2 = PersonalSummarizerWk(
                tools=[
                    AddMemory(),
                    VectorRetrieveMemory(add_memory_type_target=False, top_k=10),
                    UpdateMemory(),
                    DeleteMemory()
                ],
            )

            reme_summarizer_v2 = ReMeSummarizerWk(
                meta_memories=meta_memories,
                tools=[
                    SummaryAndHandsOff(
                        enable_thinking_params=False,
                        memory_agents=[personal_summarizer_v2],
                    ),
                ],
            )

            # try:
            await reme_summarizer_v2.call(messages=messages, description=description, **kwargs)
            return reme_summarizer_v2.memory_nodes, reme_summarizer_v2.messages, reme_summarizer_v2.success
            # except Exception as e:
            #     print(f"Warning: reme_summarizer_v2.call failed: {e}")
            #     return [], [], False

        else:
            raise NotImplementedError


    async def retrieve_wk(
            self,
            query: str = "",
            messages: list[dict] | None = None,
            description: str = "",
            user_id: str = "",
            assistant_id: str = "",
            top_k: int = 10,
            **kwargs,
    ):
        """Retrieves relevant memories using V2 workflow with autonomous retrieval."""

        if user_id:
            messages = self._prepare_messages(messages, user_id, assistant_id)


            meta_memories = [
                {
                    "memory_type": "personal",
                    "memory_target": user_id,
                },
            ]

            reme_retriever_v2 = ReMeRetrieverWk(
                meta_memories=meta_memories,
                tools=[
                    VectorRetrieveMemory(
                        add_memory_type_target=True,
                        enable_thinking_params=False,
                        top_k=top_k,
                    ),
                    ReadHistory(enable_thinking_params=False),
                ],
            )

            # try:
            await reme_retriever_v2.call(query=query, messages=messages, description=description, **kwargs)
            return reme_retriever_v2.output, reme_retriever_v2.messages, reme_retriever_v2.success
            # except Exception as e:
            #     print(f"Warning: reme_retriever_v2.call failed: {e}")
            #     return "error, not retrieved", [], False

        else:
            raise NotImplementedError
