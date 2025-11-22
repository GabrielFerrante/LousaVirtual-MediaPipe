# STEP 1: Import the necessary modules.
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import cv2
import numpy as np
import time

# Configurações do MediaPipe
mp_maos = mp.solutions.hands
mp_desenho = mp.solutions.drawing_utils

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
HandLandmarkerResult = mp.tasks.vision.HandLandmarkerResult
VisionRunningMode = mp.tasks.vision.RunningMode

# Variáveis globais para a lousa
lousa = None
ponta_dedo = None
cor_atual = (255, 255, 255)  # Branco
espessura = 8

# Callback para processar resultados
resultados_globais = None

def process_result(result: HandLandmarkerResult, output_image: mp.Image, timestamp_ms: int):
    global resultados_globais
    resultados_globais = result

# Create a hand landmarker instance with the live stream mode:
options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path='hand_landmarker.task'),
    running_mode=VisionRunningMode.LIVE_STREAM,
    num_hands=1,
    result_callback=process_result)

# Inicializa webcam com verificação
cap = cv2.VideoCapture(0)

# Verifica se a webcam foi inicializada corretamente
if not cap.isOpened():
    print("Erro: Não foi possível acessar a webcam")
    exit()

print("Webcam inicializada com sucesso!")

# Função para desenhar os landmarks na imagem
def draw_landmarks_on_image(rgb_image, detection_result):
    if not detection_result or not detection_result.hand_landmarks:
        return rgb_image
    
    hand_landmarks_list = detection_result.hand_landmarks
    handedness_list = detection_result.handedness
    
    # Cria uma cópia da imagem para desenhar
    annotated_image = np.copy(rgb_image)
    
    # Loop através das mãos detectadas
    for idx in range(len(hand_landmarks_list)):
        hand_landmarks = hand_landmarks_list[idx]
        
        # Desenha os pontos das juntas
        for landmark in hand_landmarks: 
            x = int(landmark.x * annotated_image.shape[1]) 
            y = int(landmark.y * annotated_image.shape[0])
            cv2.circle(annotated_image, (x, y), 3, (0, 255, 0), -1)
        
        # Desenha as conexões entre os pontos
        connections = mp_maos.HAND_CONNECTIONS
        for connection in connections:
            start_idx = connection[0] #index do ponto de inicio
            end_idx = connection[1] #index do ponto de fim
            
            start_point = hand_landmarks[start_idx] #ponto em si, do inicio
            end_point = hand_landmarks[end_idx]
            #coordenadas no MediaPipe são normalizadas entre 0 e 1, logo, temos que jogar na escala dos pixels da entrada para desenhar
            #são normalizadas para ser independente da entrada
           
            start_x = int(start_point.x * annotated_image.shape[1]) # Ex: 0.75 * 640 = 480
            start_y = int(start_point.y * annotated_image.shape[0]) # Ex: 0.60 * 480 = 288
            end_x = int(end_point.x * annotated_image.shape[1])
            end_y = int(end_point.y * annotated_image.shape[0])
            
            cv2.line(annotated_image, (start_x, start_y), (end_x, end_y), (0, 255, 0), 1)
    
    return annotated_image

with HandLandmarker.create_from_options(options) as landmarker:
    timestamp = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Erro: Não foi possível ler o frame da webcam")
            break
        
        # Espelha o frame para comportamento mais natural
        frame = cv2.flip(frame, 1)
        altura, largura, _ = frame.shape
        
        # Inicializa lousa no primeiro frame
        if lousa is None:
            lousa = np.zeros((altura, largura, 3), dtype=np.uint8)
        
        # Converte BGR para RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        # Detecta landmarks das mãos
        landmarker.detect_async(mp_image, timestamp)
        timestamp += 1
        
        # Processa os resultados se disponíveis
        if resultados_globais is not None and resultados_globais.hand_landmarks:
            # Desenha os landmarks na imagem
            frame_com_landmarks = draw_landmarks_on_image(rgb_frame, resultados_globais)
            frame_com_landmarks_bgr = cv2.cvtColor(frame_com_landmarks, cv2.COLOR_RGB2BGR)
            
            # Para cada mão detectada
            for hand_landmarks in resultados_globais.hand_landmarks:
                # Pega a ponta do dedo indicador (landmark 8)
                if len(hand_landmarks) > 8:
                    landmark_ponta = hand_landmarks[8]
                    x = int(landmark_ponta.x * largura) #desnormalizando para a escala de pixels
                    y = int(landmark_ponta.y * altura) #desnormalizando
                    
                    ponta_dedo_atual = (x, y)
                    
                    # Desenha na lousa se temos ponto anterior
                    if ponta_dedo is not None:
                        cv2.line(lousa, ponta_dedo, ponta_dedo_atual, cor_atual, espessura) #imagem preta com rastro da cor especificada
                    
                    ponta_dedo = ponta_dedo_atual
                    
                    # Desenha um círculo na ponta do dedo para feedback visual
                    cv2.circle(frame_com_landmarks_bgr, (x, y), 10, (0, 255, 0), -1)
            
            # Usa o frame com landmarks para exibição
            frame_para_exibir = frame_com_landmarks_bgr
        else:
            ponta_dedo = None  # Reseta quando perde a detecção
            frame_para_exibir = frame
        
        # Combina frame com lousa
        # Função que aplica função de transparência, definindo um alpha para a primeira imagem e um beta para a segunda. 
        # Quem tiver maior peso, terá a imagem mais opaca.
        # No nosso caso, o frame de exibir, contém os pontos, e a imagem de fundo é a lousa preta com o rastro calculado
        #cv2.imwrite("frameEXIBIR.jpg", frame_para_exibir) #CÓDIGO PARA VER AS IMAGENS INDEPENDENTES
        #cv2.imwrite("Lousa.jpg", lousa)
        resultado = cv2.addWeighted(frame_para_exibir, 0.8, lousa, 0.4, 0)
        
        # Adiciona instruções na tela
        cv2.putText(resultado, "C: Limpar | R/G/B: Cores | Q: Sair", 
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        cv2.namedWindow('Lousa Virtual com Deteccao de Maos', cv2.WINDOW_NORMAL)
        cv2.imshow('Lousa Virtual com Deteccao de Maos', resultado)
        
        # Controles do teclado
        tecla = cv2.waitKey(1) & 0xFF
        if tecla == ord('q'):
            break
        elif tecla == ord('c'):
            lousa = np.zeros((altura, largura, 3), dtype=np.uint8)
        elif tecla == ord('r'):
            cor_atual = (0, 0, 255)  # Vermelho
        elif tecla == ord('g'):
            cor_atual = (0, 255, 0)  # Verde
        elif tecla == ord('b'):
            cor_atual = (255, 0, 0)  # Azul
        
        # Pequena pausa para evitar uso excessivo da CPU
        time.sleep(0.01)

# Libera recursos
cap.release()
cv2.destroyAllWindows()