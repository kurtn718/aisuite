"""The interface to Google's Gemini API via google-genai SDK."""

import os
import json
import pprint
from typing import List, Dict, Any, Optional, Union, BinaryIO, AsyncGenerator

from google import genai
from google.genai import types

from aisuite.framework import ChatCompletionResponse, Message
from aisuite.framework.message import (
    TranscriptionResult,
    Word,
    Segment,
    Alternative,
    StreamingTranscriptionChunk,
)
from aisuite.provider import Provider, ASRError, Audio


DEFAULT_TEMPERATURE = 0.7
ENABLE_DEBUG_MESSAGES = False

# Links.
# https://codelabs.developers.google.com/codelabs/gemini-function-calling#6
# https://cloud.google.com/vertex-ai/generative-ai/docs/multimodal/function-calling#chat-samples


class GoogleMessageConverter:
    @staticmethod
    def convert_user_role_message(message: Dict[str, Any]) -> types.Content:
        """Convert user or system messages to Google GenAI format."""
        parts = [types.Part.from_text(text=message["content"])]
        return types.Content(role="user", parts=parts)

    @staticmethod
    def convert_assistant_role_message(message: Dict[str, Any]) -> types.Content:
        """Convert assistant messages to Google GenAI format."""
        # If we have the original Content from Gemini (with thought_signature),
        # use it directly instead of reconstructing. This preserves the thought_signature
        # required for multi-turn tool calling with Gemini 3.
        if "_gemini_original_content" in message:
            if ENABLE_DEBUG_MESSAGES:
                print("\n=== Using preserved Gemini content (with thought_signature) ===")
            return message["_gemini_original_content"]

        parts = []

        if "tool_calls" in message and message["tool_calls"]:
            thought_part = message.get("_gemini_thought")

            if thought_part:
                parts.append(thought_part)

            for tool_call in message["tool_calls"]:
                function_call = tool_call["function"]
                func_call_args = json.loads(function_call["arguments"])
                func_call = types.FunctionCall(
                    name=function_call["name"], args=func_call_args
                )

                part = types.Part(function_call=func_call)
                parts.append(part)
        else:
            parts = [types.Part.from_text(text=message["content"])]

        return types.Content(role="model", parts=parts)

    @staticmethod
    def convert_tool_role_message(message: Dict[str, Any]) -> types.Content:
        """Convert tool messages to Google GenAI format.

        Returns a Content object with role='tool' containing the function_response Part.
        Per Google docs: tool results use role="tool", not role="user"
        """
        if "content" not in message:
            raise ValueError("Tool result message must have a content field")

        try:
            content_json = json.loads(message["content"])
            part = types.Part.from_function_response(
                name=message["name"], response=content_json
            )
            # Note: Some SDK versions require role="user" for tool results
            # even though docs show role="tool"
            return types.Content(role="user", parts=[part])
        except json.JSONDecodeError:
            raise ValueError("Tool result message must be valid JSON")

    @staticmethod
    def convert_request(messages: List[Dict[str, Any]]) -> List[types.Content]:
        """Convert messages to Google GenAI format."""
        # Convert all messages to dicts if they're Message objects
        messages = [
            message.model_dump() if hasattr(message, "model_dump") else message
            for message in messages
        ]

        if ENABLE_DEBUG_MESSAGES:
            print("\n=== Converting request messages ===")
            print("Input messages:")
            pprint.pprint(messages)

        formatted_messages = []
        for message in messages:
            if message["role"] == "tool":
                formatted_messages.append(
                    GoogleMessageConverter.convert_tool_role_message(message)
                )
            elif message["role"] == "assistant":
                formatted_messages.append(
                    GoogleMessageConverter.convert_assistant_role_message(message)
                )
            else:  # user or system role
                formatted_messages.append(
                    GoogleMessageConverter.convert_user_role_message(message)
                )

        if ENABLE_DEBUG_MESSAGES:
            print("Formatted messages for Google:")
            pprint.pprint(formatted_messages)

        return formatted_messages

    @staticmethod
    def convert_response(response) -> ChatCompletionResponse:
        """Normalize the response from Vertex AI to match OpenAI's response format."""
        openai_response = ChatCompletionResponse()

        if ENABLE_DEBUG_MESSAGES:
            print("\n=== Converting response from Google ===")
            print("Raw response:")
            pprint.pprint(response)

        # TODO: We need to go through each part, because function call may not be the first part.
        #       Currently, we are only handling the first part, but this is not enough.
        #
        # This is a valid response:
        # candidates {
        #   content {
        #     role: "model"
        #     parts {
        #       text: "The current temperature in San Francisco is 72 degrees Celsius. \n\n"
        #     }
        #     parts {
        #       function_call {
        #         name: "is_it_raining"
        #         args {
        #           fields {
        #             key: "location"
        #             value {
        #               string_value: "San Francisco"
        #             }
        #           }
        #         }
        #       }
        #     }
        #   }
        #   finish_reason: STOP

        if not response.candidates or len(response.candidates) == 0:
            raise ValueError("Response has no candidates")

        candidate = response.candidates[0]

        if not candidate.content or not candidate.content.parts:
            finish_reason = getattr(candidate, "finish_reason", "UNKNOWN")
            blocked = getattr(candidate, "blocked", False)
            error_msg = f"Response candidate has no content or parts. finish_reason={finish_reason}, blocked={blocked}"

            if hasattr(candidate, "safety_ratings"):
                error_msg += f", safety_ratings={candidate.safety_ratings}"

            raise ValueError(error_msg)

        if len(candidate.content.parts) == 0:
            raise ValueError("Response has no content parts")

        # Gemini 3 with thinking enabled returns multiple parts:
        # - Part 0: thought=True with reasoning text
        # - Part 1: function_call with tool invocation
        # Iterate through all parts to find both.
        function_call_part = None
        thought_part = None

        for part in response.candidates[0].content.parts:
            if hasattr(part, "function_call") and part.function_call:
                function_call_part = part
            if hasattr(part, "thought") and part.thought:
                thought_part = part

        if function_call_part:
            function_call = function_call_part.function_call
            args_dict = (
                dict(function_call.args)
                if hasattr(function_call.args, "items")
                else function_call.args
            )
            thought = thought_part if thought_part else None

            if ENABLE_DEBUG_MESSAGES:
                print("\n=== Processing function call ===")
                print(f"Function name: {function_call.name}")
                print("Function arguments:")
                pprint.pprint(args_dict)
                if thought:
                    print("Thought process:")
                    pprint.pprint(thought)

            message_dict = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "type": "function",
                        "id": f"call_{hash(function_call.name)}",  # Generate a unique ID
                        "function": {
                            "name": function_call.name,
                            "arguments": json.dumps(args_dict),
                        },
                    }
                ],
                "refusal": None,
            }

            # Preserve the original Content object from Gemini.
            # This includes the thought_signature required for multi-turn tool calling.
            # See: https://cloud.google.com/vertex-ai/generative-ai/docs/thought-signatures
            message_dict["_gemini_original_content"] = response.candidates[0].content

            if thought:
                message_dict["_gemini_thought"] = thought

            openai_response.choices[0].message = Message(**message_dict)

            # Restore as attributes (Pydantic strips custom fields)
            openai_response.choices[
                0
            ].message._gemini_original_content = response.candidates[0].content
            if thought:
                openai_response.choices[0].message._gemini_thought = thought

            openai_response.choices[0].finish_reason = "tool_calls"
        else:
            openai_response.choices[0].message.content = (
                response.candidates[0].content.parts[0].text
            )
            openai_response.choices[0].finish_reason = "stop"

        return openai_response


class GoogleProvider(Provider):
    """Implements the ProviderInterface for interacting with Google's Gemini API."""

    def __init__(self, **config):
        """Set up the Google GenAI client.

        Supports two authentication modes:
        1. API Key (AI Studio): GOOGLE_API_KEY or GEMINI_API_KEY
        2. Vertex AI: GOOGLE_PROJECT_ID + GOOGLE_REGION
        """
        super().__init__()

        api_key = (
            config.get("api_key")
            or os.getenv("GEMINI_API_KEY")
            or os.getenv("GOOGLE_API_KEY")
        )

        if api_key:
            self.client = genai.Client(api_key=api_key)
        else:
            self.project_id = config.get("project_id") or os.getenv("GOOGLE_PROJECT_ID")
            self.location = config.get("region") or os.getenv("GOOGLE_REGION")

            if not self.project_id or not self.location:
                raise EnvironmentError(
                    "Missing required Google environment variables: "
                    "Either GOOGLE_API_KEY/GEMINI_API_KEY or GOOGLE_PROJECT_ID + GOOGLE_REGION. "
                    "Please refer to the setup guide: /guides/google.md."
                )

            self.client = genai.Client(
                vertexai=True, project=self.project_id, location=self.location
            )

        self.transformer = GoogleMessageConverter()

        # Initialize Speech client lazily
        self._speech_client = None

        # Initialize audio functionality
        self.audio = GoogleAudio(self)

    def chat_completions_create(self, model, messages, **kwargs):
        """Request chat completions from the Google GenAI API.

        Args:
        ----
            model (str): Identifies the specific provider/model to use.
            messages (list of dict): A list of message objects in chat history.
            kwargs (dict): Optional arguments for the Google GenAI API.

        Returns:
        -------
            The ChatCompletionResponse with the completion result.

        """
        if ENABLE_DEBUG_MESSAGES:
            print("\n=== chat_completions_create called ===")
            print(f"Model: {model}")
            print(f"Temperature: {kwargs.get('temperature', DEFAULT_TEMPERATURE)}")
            print(f"Has tools: {'tools' in kwargs}")

        temperature = kwargs.get("temperature", DEFAULT_TEMPERATURE)
        message_history = self.transformer.convert_request(messages)

        system_instruction = None
        for msg in messages:
            if isinstance(msg, dict) and msg.get("role") == "system":
                system_instruction = msg.get("content")
                break

        tools = None
        if "tools" in kwargs:
            function_declarations = []
            for tool_spec in kwargs["tools"]:
                func_name = tool_spec["function"]["name"]
                func_desc = tool_spec["function"].get("description", "")
                func_params = tool_spec["function"]["parameters"].copy()
                func_params.pop("additionalProperties", None)

                function_declarations.append(
                    types.FunctionDeclaration(
                        name=func_name, description=func_desc, parameters=func_params
                    )
                )

            tools = [types.Tool(function_declarations=function_declarations)]

        config_kwargs = {
            "temperature": temperature,
        }

        if tools:
            config_kwargs["tools"] = tools

        if system_instruction:
            config_kwargs["system_instruction"] = system_instruction

        # Enable thinking for Gemini 3 models.
        # Gemini 3 requires thought_signatures for multi-turn tool calling.
        # SDK v1.56+ uses thinkingLevel enum (MINIMAL, LOW, MEDIUM, HIGH).
        # Must be enabled for ALL turns, not just when tools are in current call.
        # Gemini 3 Pro only supports HIGH, Flash supports MEDIUM/LOW/MINIMAL.
        if "gemini-3" in model or "gemini-2.5" in model:
            thinking_level = (
                types.ThinkingLevel.HIGH
                if "pro" in model.lower()
                else types.ThinkingLevel.MEDIUM
            )
            config_kwargs["thinking_config"] = types.ThinkingConfig(
                thinkingLevel=thinking_level
            )

        config = types.GenerateContentConfig(**config_kwargs)

        if ENABLE_DEBUG_MESSAGES:
            print("\n=== Sending request to Google ===")
            print(f"Config kwargs:")
            pprint.pprint(config_kwargs)
            print(f"Message history length: {len(message_history)}")

        if len(message_history) == 1:
            if ENABLE_DEBUG_MESSAGES:
                print("Using generate_content (single message)")
            response = self.client.models.generate_content(
                model=model, contents=message_history[0].parts, config=config
            )
        else:
            if ENABLE_DEBUG_MESSAGES:
                print("Using chat.send_message (multi-turn)")
            history = message_history[:-1]
            last_message = message_history[-1]

            chat = self.client.chats.create(model=model, config=config, history=history)

            response = chat.send_message(last_message.parts)

        return self.transformer.convert_response(response)

    @property
    def speech_client(self):
        """Lazy initialization of Google Cloud Speech client."""
        if self._speech_client is None:
            try:
                from google.cloud import speech

                self._speech_client = speech.SpeechClient()
            except ImportError:
                raise ImportError(
                    "google-cloud-speech is required for ASR functionality. "
                    "Install it with: pip install google-cloud-speech"
                )
        return self._speech_client


# Audio Classes
class GoogleAudio(Audio):
    """Google Audio functionality container."""

    def __init__(self, provider):
        super().__init__()
        self.provider = provider
        self.transcriptions = self.Transcriptions(provider)

    class Transcriptions(Audio.Transcription):
        """Google Audio Transcriptions functionality."""

        def __init__(self, provider):
            self.provider = provider

        def create(
            self,
            model: str,
            file: Union[str, BinaryIO],
            **kwargs,
        ) -> TranscriptionResult:
            """
            Create audio transcription using Google Cloud Speech-to-Text API.

            All parameters are already validated and mapped by the Client layer.
            This is a simple pass-through to the Google API.
            """
            try:
                from google.cloud import speech

                # Set defaults
                kwargs["model"] = model if model != "default" else "latest_long"
                kwargs.setdefault("sample_rate_hertz", 16000)
                kwargs.setdefault("enable_automatic_punctuation", True)

                audio_data = self._read_audio_data(file)
                audio = speech.RecognitionAudio(content=audio_data)
                config = self._build_recognition_config(kwargs, speech, file)

                response = self.provider.speech_client.recognize(
                    config=config, audio=audio
                )
                return self._parse_google_response(response)

            except ImportError:
                raise ASRError(
                    "google-cloud-speech is required for ASR functionality. "
                    "Install it with: pip install google-cloud-speech"
                )
            except Exception as e:
                raise ASRError(f"Google Speech-to-Text error: {e}") from e

        async def create_stream_output(
            self,
            model: str,
            file: Union[str, BinaryIO],
            **kwargs,
        ) -> AsyncGenerator[StreamingTranscriptionChunk, None]:
            """
            Create streaming audio transcription using Google Cloud Speech-to-Text API.

            All parameters are already validated and mapped by the Client layer.
            This implementation handles streaming with Google's API.
            """
            try:
                from google.cloud import speech

                # Set defaults
                kwargs["model"] = model if model != "default" else "latest_long"
                kwargs.setdefault("sample_rate_hertz", 16000)
                kwargs.setdefault("enable_automatic_punctuation", True)

                config = self._build_recognition_config(kwargs, speech, file)
                streaming_config = speech.StreamingRecognitionConfig(
                    config=config, interim_results=True, single_utterance=False
                )

                audio_data = self._read_audio_data(file)
                request_generator = self._create_streaming_requests(
                    speech, streaming_config, audio_data
                )

                responses = self.provider.speech_client.streaming_recognize(
                    config=streaming_config, requests=request_generator
                )

                for response in responses:
                    for result in response.results:
                        if result.alternatives:
                            alternative = result.alternatives[0]
                            yield StreamingTranscriptionChunk(
                                text=alternative.transcript,
                                is_final=result.is_final,
                                confidence=getattr(alternative, "confidence", None),
                            )

            except ImportError:
                raise ASRError(
                    "google-cloud-speech is required for ASR functionality. "
                    "Install it with: pip install google-cloud-speech"
                )
            except Exception as e:
                raise ASRError(f"Google Speech-to-Text streaming error: {e}") from e

        def _read_audio_data(self, file: Union[str, BinaryIO]) -> bytes:
            """Read audio data from file or file-like object."""
            if isinstance(file, str):
                with open(file, "rb") as audio_file:
                    return audio_file.read()
            else:
                return file.read()

        def _detect_audio_encoding(self, file: Union[str, BinaryIO], speech):
            """Detect audio encoding based on file extension or content."""
            if isinstance(file, str):
                # File path - detect by extension
                file_lower = file.lower()
                if file_lower.endswith(".mp3"):
                    return speech.RecognitionConfig.AudioEncoding.MP3
                elif file_lower.endswith(".flac"):
                    return speech.RecognitionConfig.AudioEncoding.FLAC
                elif file_lower.endswith(".wav"):
                    return speech.RecognitionConfig.AudioEncoding.LINEAR16
                elif file_lower.endswith(".ogg"):
                    return speech.RecognitionConfig.AudioEncoding.OGG_OPUS
                elif file_lower.endswith(".webm"):
                    return speech.RecognitionConfig.AudioEncoding.WEBM_OPUS

            # Default to LINEAR16 for unknown formats
            return speech.RecognitionConfig.AudioEncoding.LINEAR16

        def _build_recognition_config(
            self, params: dict, speech, file: Union[str, BinaryIO]
        ):
            """Build Google Speech RecognitionConfig from parameters."""
            # Auto-detect encoding if not specified
            encoding = params.get("encoding")
            if encoding is None:
                encoding = self._detect_audio_encoding(file, speech)

            config_params = {
                "encoding": encoding,
                "sample_rate_hertz": params.get("sample_rate_hertz", 16000),
                "language_code": params.get("language_code", "en-US"),
                "enable_word_time_offsets": True,
                "enable_word_confidence": True,
                "enable_automatic_punctuation": params.get(
                    "enable_automatic_punctuation", True
                ),
                "model": params["model"],
            }

            for param in ["max_alternatives", "profanity_filter", "speech_contexts"]:
                if param in params:
                    config_params[param] = params[param]

            return speech.RecognitionConfig(**config_params)

        def _create_streaming_requests(
            self, speech, streaming_config, audio_data: bytes
        ):
            """Create streaming requests generator for Google Speech API."""

            def request_generator():
                chunk_size = 8192
                for i in range(0, len(audio_data), chunk_size):
                    chunk = audio_data[i : i + chunk_size]
                    yield speech.StreamingRecognizeRequest(audio_content=chunk)

            return request_generator()

        def _parse_google_response(self, response) -> TranscriptionResult:
            """Convert Google Speech-to-Text response to unified TranscriptionResult."""
            if not response.results or not response.results[0].alternatives:
                return TranscriptionResult(
                    text="", language=None, confidence=None, task="transcribe"
                )

            best_result = response.results[0]
            best_alternative = best_result.alternatives[0]
            text = best_alternative.transcript
            confidence = getattr(best_alternative, "confidence", None)

            words = []
            if hasattr(best_alternative, "words") and best_alternative.words:
                words = [
                    Word(
                        word=word.word,
                        start=(
                            word.start_time.total_seconds()
                            if hasattr(word, "start_time")
                            else 0.0
                        ),
                        end=(
                            word.end_time.total_seconds()
                            if hasattr(word, "end_time")
                            else 0.0
                        ),
                        confidence=getattr(word, "confidence", None),
                    )
                    for word in best_alternative.words
                ]

            alternatives = [
                Alternative(
                    transcript=alt.transcript,
                    confidence=getattr(alt, "confidence", None),
                )
                for alt in best_result.alternatives
            ]

            segments = []
            if words:
                segments = [
                    Segment(
                        id=0,
                        seek=0,
                        start=words[0].start,
                        end=words[-1].end,
                        text=text,
                        tokens=[],
                        temperature=0.0,
                        avg_logprob=0.0,
                        compression_ratio=0.0,
                        no_speech_prob=0.0,
                    )
                ]

            return TranscriptionResult(
                text=text,
                language=None,
                confidence=confidence,
                task="transcribe",
                words=words or None,
                alternatives=alternatives or None,
                segments=segments or None,
            )
