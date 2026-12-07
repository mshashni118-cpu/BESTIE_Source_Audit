package com.example.llama

import android.app.Activity
import android.os.Bundle
import android.graphics.Color
import android.view.Gravity
import android.widget.Button
import android.widget.LinearLayout
import android.widget.TextView

class NeuralVoiceTestActivity : Activity() {

    private lateinit var neuralVoice: BestieNeuralVoice
    private lateinit var statusText: TextView

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        neuralVoice = BestieNeuralVoice(this)
        neuralVoice.initialize()

        val layout = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER
            setPadding(30, 30, 30, 30)
            setBackgroundColor(Color.rgb(28, 37, 47))
        }

        val title = TextView(this).apply {
            text = "BESTIE NEURAL VOICE TEST"
            textSize = 23f
            setTextColor(Color.WHITE)
            gravity = Gravity.CENTER
        }

        statusText = TextView(this).apply {
            text = "Neural voice engine initializing..."
            textSize = 16f
            setTextColor(Color.GREEN)
            gravity = Gravity.CENTER
        }

        val tamilButton = Button(this).apply {
            text = "TEST TAMIL - RASA FEMALE"
        }

        val englishButton = Button(this).apply {
            text = "TEST ENGLISH - AMY FEMALE"
        }

        val stopButton = Button(this).apply {
            text = "STOP SPEECH"
        }

        layout.addView(title)
        layout.addView(statusText)
        layout.addView(tamilButton)
        layout.addView(englishButton)
        layout.addView(stopButton)

        setContentView(layout)

        tamilButton.setOnClickListener {
            statusText.text = "Generating Tamil neural speech..."

            neuralVoice.speakTamil(
                "வணக்கம்! நான் பெஸ்டி. உங்களுக்கு எப்படி உதவ வேண்டும்?"
            )
        }

        englishButton.setOnClickListener {
            statusText.text = "Generating English neural speech..."

            neuralVoice.speakEnglish(
                "Hello! I am BESTIE. How can I help you today?"
            )
        }

        stopButton.setOnClickListener {
            neuralVoice.stopAudio()
            statusText.text = "Speech stopped."
        }
    }

    override fun onDestroy() {
        neuralVoice.release()
        super.onDestroy()
    }
}
