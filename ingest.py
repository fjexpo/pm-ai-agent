import os
from dotenv import load_dotenv

import os
from dotenv import load_dotenv

# 1. Cargar el archivo .env
load_dotenv()

# --- AÑADE ESTO PARA DEPURAR ---
api_key = os.getenv("OPENAI_API_KEY")
print(f"Buscando archivo .env en: {os.getcwd()}")
if api_key:
    print(f"API Key encontrada: {api_key[:5]}... (oculto por seguridad)")
else:
    print("ERROR: No se encontró la API Key. Revisa el archivo .env")
# -------------------------------

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

# Cargar la configuración del archivo .env
load_dotenv()

def crear_base_de_datos():
    # 1. LOCALIZAR EL DOCUMENTO
    # Asegúrate de poner un PDF en tu carpeta y que el nombre coincida aquí
    nombre_pdf = "KLH_VA_1 SP.PDF" 
    
    if not os.path.exists(nombre_pdf):
        print(f"Error: No encuentro el archivo {nombre_pdf} en la carpeta.")
        return

    print("--- Iniciando procesamiento ---")

    # 2. LEER EL PDF
    loader = PyPDFLoader(nombre_pdf)
    paginas = loader.load()
    print(f"Documento cargado: {len(paginas)} páginas encontradas.")

    # 3. TROCEAR EL TEXTO (Chunking)
    # Los modelos de IA no pueden leer 100 páginas de golpe. 
    # Cortamos el texto en trozos de 1000 caracteres con un solapamiento de 100 
    # para que no se pierda el contexto entre trozo y trozo.
    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    trozos = text_splitter.split_documents(paginas)
    print(f"Texto dividido en {len(trozos)} fragmentos.")

    # 4. CREAR EMBEDDINGS Y GUARDAR EN BASE DE DATOS (Vector Store)
    # Aquí es donde ocurre la magia: convertimos texto en números (vectores)
    print("Convirtiendo texto en vectores... (esto puede tardar unos segundos)")
    vectorstore = Chroma.from_documents(
        documents=trozos,
        embedding=OpenAIEmbeddings(),
        persist_directory="./db_proyecto" # Carpeta donde se guardará la "memoria"
    )
    
    print("--- ¡Éxito! Base de datos creada en la carpeta 'db_proyecto' ---")

if __name__ == "__main__":
    crear_base_de_datos()