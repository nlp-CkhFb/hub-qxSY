import os

from service.file_origanization_service import FileOrganizationService
from model.file_originization_model import FileOriginationModel
from harness.file_origanization_harness import FileOrganizationHarness


if __name__ == "__main__":
    LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.deepseek.com")
    LLM_API_KEY = os.getenv("LLM_API_KEY", "dummy")
    LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-flash")
    model = FileOriginationModel(api_key=LLM_API_KEY, base_url=LLM_BASE_URL, model_name=LLM_MODEL)
    harness = FileOrganizationHarness()
    service = FileOrganizationService(model, harness)
    service.organize_files_function_call("D:\\test")